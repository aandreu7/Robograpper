"""Franka manipulation in Isaac Sim: joint planning, differential IK, grasping and basket transport.

The privileged reference tracks fruit bodies directly. The visual controller only
shares robot kinematics, actuator commands and trajectory primitives.
"""

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
import warp as wp
from scipy.spatial.transform import Rotation
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, Usd, UsdGeom, UsdPhysics

import isaacsim.robot_motion.experimental.motion_generation as mg
from isaacsim.core.experimental.objects import Cone, Cylinder, Mesh, Sphere
from isaacsim.robot_motion.cumotion import (
    CumotionWorldInterface,
    GraphBasedMotionPlanner,
    RmpFlowController,
    load_cumotion_supported_robot,
)
from isaacsim.robot_motion.experimental.motion_generation import (
    ObstacleConfiguration,
    ObstacleStrategy,
    TrackableApi,
    WorldBinding,
)
from isaacsim.robot_motion.experimental.motion_generation import SceneQuery

_S = {}
_DT = 1.0 / 60.0
_STANDOFF = 0.12
_TOL_CATCH = 0.004
_MAX_CATCH_ITERS = 35
_STALL_WINDOW = 6
_STALL_MIN_IMPROVEMENT = 0.001
_MAX_REACH = 0.80
_HOLD_TOL = 0.06


# ------------------------------------------------------------------ utilities

def _app():
    return omni.kit.app.get_app()


def _updates(n):
    for _ in range(n):
        SimulationManager.step(update_fabric=SimulationManager.is_fabric_enabled())
        if "record_step" in _S:
            _S["record_step"]()
        if _S.get("render_updates", False):
            _app().update()
    _S["t"] = _S.get("t", 0.0) + n * SimulationManager.get_physics_dt()


def _stage():
    return omni.usd.get_context().get_stage()


def _xform_world_pos(prim):
    x = UsdGeom.Xformable(prim)
    return np.array(x.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation(), dtype=float)


def _prim_bbox_center_dims(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo, hi = np.array(r.GetMin(), dtype=float), np.array(r.GetMax(), dtype=float)
    return (lo + hi) / 2.0, hi - lo


def _quat_wxyz_from_gf(q):
    return np.array([q.GetReal(), q.GetImaginary()[0], q.GetImaginary()[1], q.GetImaginary()[2]], dtype=float)


def _quat_rotate(q_wxyz, v):
    w, x, y, z = q_wxyz
    uv = np.cross([x, y, z], v)
    uuv = np.cross([x, y, z], uv)
    return v + 2.0 * (w * uv + uuv)


def _wp22(arr):
    return wp.array(np.asarray(arr, dtype=np.float32).reshape(1, -1), dtype=wp.float32)


# ------------------------------------------------------------------ setup

def setup(env_idx=0, robot_name="Franka_Front", basket_drop=None):
    """Initialize the articulation, world binding, RMPflow and trajectory planner."""
    _S.clear()
    stage = _stage()
    env_scope = f"/World/Env_{env_idx}"
    robot_path = f"{env_scope}/{robot_name}"

    tl = omni.timeline.get_timeline_interface()
    tl.play()
    _S["t"] = 0.0
    SimulationManager.initialize_physics()
    art = Articulation(robot_path)
    ok = False
    for _ in range(120):
        SimulationManager.step()
        try:
            ok = bool(art.is_physics_tensor_entity_valid())
        except Exception:
            ok = False
        if ok:
            break
    if not ok:
        raise RuntimeError("Physics tensors unavailable; check the timeline")

    dof_names = list(art.dof_names)
    finger_names = [n for n in dof_names if "finger" in n.lower()]
    arm_names = [n for n in dof_names if n not in finger_names]
    arm_idx = art.get_dof_indices(arm_names).numpy().flatten().astype(int).tolist()
    finger_idx = art.get_dof_indices(finger_names).numpy().flatten().astype(int).tolist() if finger_names else []

    link_names = list(getattr(art, "link_names", []))
    hand_candidates = [n for n in link_names if n.lower().endswith("hand") and "finger" not in n.lower()]
    hand_link = hand_candidates[0] if hand_candidates else None
    tip_candidates = [n for n in link_names if "fingertip" in n.lower()]
    if not tip_candidates:
        tip_candidates = [n for n in link_names if "finger" in n.lower()]

    robot_cfg = load_cumotion_supported_robot("franka")
    art.set_dof_gains(stiffnesses=[10000.0]*7, dampings=[500.0]*7, dof_indices=arm_idx)
    # Establish a valid reset pose instead of recording the asset's zero joints
    # (several of those zeros are outside Panda's joint limits).
    home_arm = np.array([0., -1.3, 0., -2.87, 0., 2., 0.75])
    art.set_dof_positions(positions=home_arm, dof_indices=arm_idx)
    art.set_dof_position_targets(positions=home_arm, dof_indices=arm_idx)
    art.set_dof_velocities(velocities=np.zeros(7), dof_indices=arm_idx)
    _updates(60)

    base_pos, base_ori = art.get_world_poses()
    if basket_drop is None:
        wb = _build_binding(env_scope, robot_path, art, base_pos, base_ori)
    else:
        wb = WorldBinding(world_interface=CumotionWorldInterface(device="cpu"),
                          obstacle_strategy=ObstacleStrategy(), tracked_prims=[],
                          tracked_collision_api=TrackableApi.PHYSICS_COLLISION)
        wb.initialize()
        wb.get_world_interface().update_world_to_robot_root_transforms(poses=(base_pos, base_ori))

    site_space = robot_cfg.robot_description.tool_frame_names()
    tool_frame = "panda_hand" if "panda_hand" in site_space else site_space[0]
    controller = RmpFlowController(
        cumotion_robot=robot_cfg,
        cumotion_world_interface=wb.get_world_interface(),
        robot_joint_space=dof_names,
        robot_site_space=site_space,
        tool_frame=tool_frame,
    )
    planner = GraphBasedMotionPlanner(
        cumotion_robot=robot_cfg,
        cumotion_world_interface=wb.get_world_interface(),
        tool_frame=tool_frame,
    )

    q_home = art.get_dof_positions().numpy().flatten().astype(float)

    # Home orientation and palm-to-pad offset in the USD frame.
    home_ori, tip_ori, pads_offset = None, None, np.zeros(3)
    for prim in (stage.Traverse() if basket_drop is None else []):
        if not prim.IsA(UsdGeom.Xformable):
            continue
        if hand_link and prim.GetName() == hand_link and home_ori is None:
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            home_ori = _quat_wxyz_from_gf(xf.ExtractRotationQuat())
        if tip_candidates and prim.GetName() == tip_candidates[0] and tip_ori is None:
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            tip_ori = _quat_wxyz_from_gf(xf.ExtractRotationQuat())
    if home_ori is None:
        home_ori = np.array([0.7071068, 0.0, 0.7071068, 0.0])

    basket_pos, basket_dim, stake_pos = basket_drop, None, None
    if basket_drop is None:
        basket_pos, basket_dim = _prim_bbox_center_dims(stage.GetPrimAtPath(f"{env_scope}/HarvestBasket"))
        stake_pos, _ = _prim_bbox_center_dims(stage.GetPrimAtPath(f"{env_scope}/Pot/Plant/SupportStake"))

    _S.update({
        "art": art, "wb": wb, "controller": controller, "planner": planner,
        "cfg": robot_cfg, "tool": tool_frame, "site_space": site_space,
        "dof_names": dof_names, "arm_names": arm_names, "finger_names": finger_names,
        "arm_idx": arm_idx, "finger_idx": finger_idx,
        "hand_link": hand_link, "tip_links": tip_candidates,
        "q_home": q_home, "home_ori": home_ori, "tip_ori": tip_ori,
        "pads_offset": pads_offset,
        "basket_pos": basket_pos, "basket_dim": basket_dim, "stake_pos": stake_pos,
        "env_idx": env_idx, "t": 0.0, "reset_done": False,
        "robot_path": robot_path,
    })
    _S["fruits"] = {}
    for child in (stage.GetPrimAtPath(f"{env_scope}/Pot/Plant/Tomatoes").GetChildren() if basket_drop is None else []):
        fruit = stage.GetPrimAtPath(f"{child.GetPath()}/Fruit")
        local = UsdGeom.Xformable(fruit).GetLocalTransformation().ExtractTranslation()
        _, dims = _prim_bbox_center_dims(fruit)
        _S["fruits"][child.GetName()] = (RigidPrim(str(child.GetPath())), np.array(local), float(max(dims)/2))
    # Center of the contact pads, 15 mm proximal to the URDF fingertip.
    _S["finger_bodies"] = [(RigidPrim(f"{robot_path}/{n}"), -0.015 if "tip" in n else 0.030) for n in tip_candidates]
    _S["hand_body"] = RigidPrim(f"{robot_path}/{hand_link}")
    art.set_dof_max_efforts([20.0]*len(finger_idx), dof_indices=finger_idx)
    art.set_dof_gains(stiffnesses=[4000.0]*len(finger_idx), dampings=[80.0]*len(finger_idx), dof_indices=finger_idx)
    _S["targets"] = _list_targets(env_idx) if basket_drop is None else []
    _grip(True)
    _updates(10)
    if basket_drop is None:
        _calibrate_offset()
    else:
        # Panda CAD: finger frame at 58.4 mm, pad centre another 30 mm.
        _S["pads_local"] = np.array([0., 0., .0884])
        _S["encoder_servo"] = True
    return {
        "dofs": dof_names, "fingers": finger_names, "tool": tool_frame,
        "targets": _S["targets"], "basket": [round(float(v), 3) for v in basket_pos],
        "pads_offset_mm": [round(float(v) * 1000.0, 1) for v in _S["pads_offset"]],
    }


def _build_binding(env_scope, robot_path, art, base_pos, base_ori, exclude_sub=()):
    """WorldBinding tratando los OTROS fruit como obstaculos."""
    stage = _stage()
    for prim in stage.Traverse():
        if "CumotionDebug" in prim.GetPath().pathString:
            try:
                stage.RemovePrim(prim.GetPath())
            except Exception:
                pass
    sq = SceneQuery()
    objects = sq.get_prims_in_aabb(
        search_box_origin=base_pos.numpy()[0] if base_pos.shape[0] > 0 else [0.0, 0.0, 0.0],
        search_box_minimum=[-10.0, -10.0, -10.0],
        search_box_maximum=[10.0, 10.0, 10.0],
        tracked_api=TrackableApi.PHYSICS_COLLISION,
        exclude_prim_paths=[robot_path, *exclude_sub, "/World/GroundPlane"],
    )
    keep = []
    for p in objects:
        if p.startswith(f"{env_scope}/Pot/Plant/Tomatoes"):
            if any(p.startswith(e) for e in exclude_sub):
                continue
            keep.append(p)
        else:
            keep.append(p)
    strat = ObstacleStrategy()
    strat.set_default_configuration(Mesh, ObstacleConfiguration("obb", 0.01))
    strat.set_default_configuration(Cone, ObstacleConfiguration("obb", 0.01))
    strat.set_default_configuration(Cylinder, ObstacleConfiguration("obb", 0.01))
    strat.set_default_configuration(Sphere, ObstacleConfiguration("obb", 0.002))
    wb = WorldBinding(
        world_interface=CumotionWorldInterface(device="cpu"),
        obstacle_strategy=strat,
        tracked_prims=keep,
        tracked_collision_api=TrackableApi.PHYSICS_COLLISION,
    )
    wb.initialize()
    wb.get_world_interface().update_world_to_robot_root_transforms(poses=(base_pos, base_ori))
    wb.synchronize_transforms()
    return wb


def prepare_target(name):
    """Reconstruye binding+controladores tratando los OTROS fruit como obstaculos."""
    S = _S
    env_scope = f"/World/Env_{S['env_idx']}"
    base_pos, base_ori = S["art"].get_world_poses()
    S.pop("cs", None)
    S.pop("servo_bias", None)
    S.pop("approach_q", None)
    S["wb"] = _build_binding(env_scope, S["robot_path"], S["art"], base_pos, base_ori,
                             exclude_sub=[f"{env_scope}/Pot/Plant/Tomatoes/{name}"])
    S["controller"] = RmpFlowController(
        cumotion_robot=S["cfg"],
        cumotion_world_interface=S["wb"].get_world_interface(),
        robot_joint_space=S["dof_names"],
        robot_site_space=S["site_space"],
        tool_frame=S["tool"])
    S["planner"] = GraphBasedMotionPlanner(
        cumotion_robot=S["cfg"],
        cumotion_world_interface=S["wb"].get_world_interface(), tool_frame=S["tool"])
    S["reset_done"] = False
    return True


def _list_targets(env_idx):
    stage = _stage()
    out = []
    tom_root = stage.GetPrimAtPath(f"/World/Env_{env_idx}/Pot/Plant/Tomatoes")
    base = np.array(_stage_robot_base())
    for child in tom_root.GetChildren():
        fruit = stage.GetPrimAtPath(f"{child.GetPath()}/Fruit")
        if fruit and fruit.IsValid():
            p = _xform_world_pos(fruit)
            out.append({"name": child.GetName(), "pos": p, "dist": float(np.linalg.norm(p - base))})
    out.sort(key=lambda d: d["dist"])
    return [{"name": d["name"]} for d in out]


def _stage_robot_base():
    art = _S["art"]
    pos, _ = art.get_world_poses()
    return pos.numpy()[0]


def _fruit_live(name):
    body, local, radius = _S["fruits"][name]
    p, q = body.get_world_poses()
    return p.numpy()[0].astype(float) + _quat_rotate(q.numpy()[0], local), radius


def _fruit_authored(name):
    stage = _stage()
    env_idx = _S["env_idx"]
    fruit = stage.GetPrimAtPath(f"/World/Env_{env_idx}/Pot/Plant/Tomatoes/{name}/Fruit")
    if not (fruit and fruit.IsValid()):
        raise ValueError(f"Invalid fruit: {name}")
    pos = _xform_world_pos(fruit)
    _, dims = _prim_bbox_center_dims(fruit)
    return pos, float(np.max(dims) / 2.0)


def _tool_fk():
    """Compute the palm pose in world coordinates with forward kinematics."""
    art, cfg = _S["art"], _S["cfg"]
    n = cfg.robot_description.num_cspace_coords()
    cnames = [cfg.robot_description.cspace_coord_name(i) for i in range(n)]
    q_all = art.get_dof_positions().numpy().flatten().astype(float)
    dnames = _S["dof_names"]
    q = np.array([q_all[dnames.index(cn)] for cn in cnames], dtype=np.float64)
    fk = cfg.kinematics.pose(q, _S["tool"])
    bp, bq = art.get_world_poses()
    base = Rotation.from_quat(bq.numpy()[0][[1, 2, 3, 0]])
    return bp.numpy()[0]+base.apply(np.array(fk.translation)), base*Rotation.from_matrix(np.array(fk.rotation.matrix()))


def _ee_tool_world():
    return _tool_fk()[0]


def _pads_center():
    """Measure the midpoint of the two physical finger pads."""
    pts = []
    for body, offset in _S["finger_bodies"]:
        p, q = body.get_world_poses()
        # Panda finger origins are at the finger bases; pad center is distal.
        pts.append(p.numpy()[0] + _quat_rotate(q.numpy()[0], np.array([0., 0., offset])))
    if len(pts) != 2:
        raise RuntimeError("Both finger pads are required for grasp validation")
    return np.mean(pts, axis=0)


def _calibrate_offset():
    """Measure the palm-to-pad offset at home."""
    _S["pads_offset"] = _pads_center() - _ee_tool_world()
    _, q = _S["hand_body"].get_world_poses()
    quat = q.numpy()[0].astype(float)
    _S["pads_local"] = _quat_rotate(quat * np.array([1., -1., -1., -1.]), _S["pads_offset"])
    return _S["pads_offset"]


def _estimated_state():
    art = _S["art"]
    q = art.get_dof_positions().numpy().reshape(1, -1).astype(np.float32)
    qd = art.get_dof_velocities().numpy().reshape(1, -1).astype(np.float32)
    names = _S["dof_names"]
    return mg.RobotState(
        joints=mg.JointState.from_name(
            robot_joint_space=names,
            positions=(names, wp.array(q, dtype=wp.float32)),
            velocities=(names, wp.array(qd, dtype=wp.float32)),
        ),
    )


def _setpoint_state(pos, ori_wxyz):
    tool = _S["tool"]
    return mg.RobotState(
        sites=mg.SpatialState.from_name(
            spatial_space=_S["site_space"],
            positions=([tool], _wp22(pos)),
            orientations=([tool], _wp22(ori_wxyz)),
        )
    )


def _apply_desired(desired):
    art = _S["art"]
    pos = desired.joints.positions.numpy().flatten()
    idx = desired.joints.position_indices.numpy().flatten().astype(int).tolist()
    name_of = {i: n for i, n in enumerate(_S["dof_names"])}
    arm_pos, arm_dof = [], []
    for p, i in zip(pos, idx):
        if name_of.get(i) in _S["arm_names"]:
            arm_pos.append(float(p))
            arm_dof.append(int(i))
    if arm_pos:
        art.set_dof_position_targets(positions=np.array(arm_pos), dof_indices=arm_dof)


def _grip(open_it, gap=None):
    art = _S["art"]
    if not _S["finger_idx"]:
        return
    v = 0.04 if open_it else max(0.005, min(0.04, (gap or 0.02) / 2.0))
    art.set_dof_position_targets(positions=np.array([v] * len(_S["finger_idx"])), dof_indices=_S["finger_idx"])
    _updates(15)


def _classify(t_pos):
    sx, sy = t_pos[0] - _S["stake_pos"][0], t_pos[1] - _S["stake_pos"][1]
    # Local +Z enters the fruit, local +Y is the horizontal closing axis.
    direction = np.array([-sx, -sy, 0.0])
    direction /= np.linalg.norm(direction)
    closing = np.cross(direction, [0., 0., 1.])
    matrix = np.column_stack((np.cross(closing, direction), closing, direction))
    xyzw = Rotation.from_matrix(matrix).as_quat()
    ori = xyzw[[3, 0, 1, 2]]
    _S["pads_offset"] = _quat_rotate(ori, _S["pads_local"])
    if abs(sy) > abs(sx) and abs(sy) > 0.05:
        if sy > 0:
            return "North side (+Y)", direction, ori
        return "South side (-Y)", direction, ori
    return "Front (-X)", direction, ori


def _rmpflow_to(target_pos, target_ori, steps, warm_reset=False):
    art, ctrl = _S["art"], _S["controller"]
    est = _estimated_state()
    sp = _setpoint_state(target_pos, target_ori)
    if warm_reset or not _S["reset_done"]:
        _S["reset_done"] = ctrl.reset(est, sp, _S.get("t", 0.0))
    wb = _S["wb"]
    for k in range(steps):
        wb.synchronize_transforms()
        est = _estimated_state()
        desired = ctrl.forward(est, sp, _S.get("t", 0.0))
        if desired is not None and desired.joints.positions is not None:
            _apply_desired(desired)
        _updates(1)
    return float(np.linalg.norm(np.array(target_pos, dtype=float) - _ee_tool_world()))


def _run_trajectory(traj, timeout_s=30.0):
    art = _S["art"]
    trace = [art.get_dof_position_targets(dof_indices=_S["arm_idx"]).numpy().flatten().copy()]
    _S["last_trajectory_trace"] = trace
    t, dt, steps = 0.0, _DT, 0
    while t <= traj.duration and steps * dt < timeout_s:
        tgt = traj.get_target_state(t)
        if tgt is not None and tgt.joints.positions is not None:
            pos = tgt.joints.positions.numpy().flatten()
            idx = tgt.joints.position_indices.numpy().flatten().astype(int).tolist()
            name_of = {i: n for i, n in enumerate(_S["dof_names"])}
            ap, ad = [], []
            for p, i in zip(pos, idx):
                if name_of.get(i) in _S["arm_names"]:
                    ap.append(float(p))
                    ad.append(int(i))
            if ap:
                art.set_dof_position_targets(positions=np.array(ap), dof_indices=ad)
        _updates(1)
        trace.append(art.get_dof_position_targets(dof_indices=_S["arm_idx"]).numpy().flatten().copy())
        t += dt
        steps += 1
    if t < traj.duration:
        return False
    final = traj.get_target_state(traj.duration)
    if final is None or final.joints.positions is None:
        return False
    for _ in range(60):
        _apply_desired(final)
        _updates(1)
    trace.append(art.get_dof_position_targets(dof_indices=_S["arm_idx"]).numpy().flatten().copy())
    names = final.joints.position_names
    measured = art.get_dof_positions().numpy().flatten()
    wanted = final.joints.positions.numpy().flatten()
    return all(abs(measured[_S["dof_names"].index(n)] - p) < 0.025
               for n, p in zip(names, wanted) if n in _S["arm_names"])


def _plan_execute_to_pose(pos, ori):
    art, planner = _S["art"], _S["planner"]
    q_now = art.get_dof_positions(dof_indices=_S["arm_idx"]).numpy().flatten().astype(np.float64)
    _S["wb"].synchronize_transforms()
    path = planner.plan_to_pose_target(q_initial=q_now, position=np.asarray(pos, dtype=float),
                                       orientation=np.asarray(ori, dtype=float))
    if path is None:
        return False
    traj = path.to_minimal_time_joint_trajectory(
        max_velocities=np.array([2.0] * 7), max_accelerations=np.array([2.0] * 7),
        robot_joint_space=_S["dof_names"], active_joints=_S["cfg"].controlled_joint_names)
    if traj is None:
        return False
    return _run_trajectory(traj)


def _servo_step(position, orientation):
    """Damped differential IK at the measured palm, with joint step limits."""
    art = _S["art"]
    if _S.get("encoder_servo"):
        position_now, actual = _tool_fk()
        joints = art.get_dof_positions(dof_indices=_S["arm_idx"]).numpy().flatten().astype(float)
        local = np.asarray(_S["cfg"].kinematics.jacobian(joints, _S["tool"]))
        _, quat = art.get_world_poses()
        base_rotation = Rotation.from_quat(quat.numpy()[0][[1, 2, 3, 0]]).as_matrix()
        matrix = np.vstack((base_rotation @ local[:3], base_rotation @ local[3:]))
    else:
        p, q = _S["hand_body"].get_world_poses()
        position_now = p.numpy()[0]
        actual = Rotation.from_quat(q.numpy()[0][[1, 2, 3, 0]])
        jac = art.get_jacobian_matrices().numpy()[0]
        hand_index = int(art.get_link_indices(_S["hand_link"]).numpy()[0])
        fixed = jac.shape[0] == len(art.link_names)-1
        columns = np.array(_S["arm_idx"]) + (0 if fixed else 6)
        matrix = jac[hand_index-(1 if fixed else 0)][:, columns]
    goal = Rotation.from_quat(np.asarray(orientation)[[1, 2, 3, 0]])
    error = np.r_[np.asarray(position)-position_now, (goal*actual.inv()).as_rotvec()]
    error[:3] = np.clip(error[:3], -0.003, 0.003)
    error[3:] = np.clip(error[3:], -0.025, 0.025)
    delta = matrix.T @ np.linalg.solve(matrix@matrix.T + 0.0004*np.eye(6), error)
    current = art.get_dof_positions(dof_indices=_S["arm_idx"]).numpy().flatten()
    art.set_dof_position_targets(positions=current+np.clip(delta, -0.015, 0.015), dof_indices=_S["arm_idx"])
    _updates(1)
    if _S.get("record_insertion"):
        _S["insertion_trace"].append(art.get_dof_position_targets(dof_indices=_S["arm_idx"]).numpy().flatten().copy())


def _linear_to(position, orientation, speed=0.025):
    """Follow a Cartesian segment; reject excessive measured cross-track error."""
    start = _ee_tool_world().copy()
    segment = np.asarray(position)-start
    length = float(np.linalg.norm(segment))
    count = max(1, int(np.ceil(length/(speed*SimulationManager.get_physics_dt()))))
    for k in range(1, count+1):
        _servo_step(start+segment*k/count, orientation)
        measured = _ee_tool_world()
        fraction = np.clip(np.dot(measured-start, segment)/max(length*length, 1e-12), 0, 1)
        deviation = np.linalg.norm(measured-start-fraction*segment)
        if deviation > 0.012:
            raise RuntimeError(f"LINEAR: cross-track deviation {deviation*1000:.1f} mm")
    for _ in range(120):
        if np.linalg.norm(np.asarray(position)-_ee_tool_world()) < 0.004:
            return True
        _servo_step(position, orientation)
    raise RuntimeError(f"LINEAR: did not converge ({np.linalg.norm(np.asarray(position)-_ee_tool_world())*1000:.1f} mm)")


# ------------------------------------------------------------------ stages

def approach(name, max_reach=None):
    """Plan the approach to a pre-grasp pose."""
    t_pos, _ = _fruit_live(name)
    return approach_point(name, t_pos, max_reach)


def approach_point(name, t_pos, max_reach=None):
    base = np.array(_stage_robot_base())
    if max_reach is not None and float(np.linalg.norm(t_pos - base)) > max_reach:
        return {"unreachable": True, "dist_m": round(float(np.linalg.norm(t_pos - base)), 3)}
    sector, app_dir, ori = _classify(t_pos)
    tgt = t_pos - _STANDOFF * app_dir - _S["pads_offset"]
    _S["cur"] = {"name": name, "app_dir": app_dir, "ori": ori}
    _S["reset_done"] = False
    safety = t_pos - 0.18*app_dir - _S["pads_offset"]
    _S["cur"]["safety"] = safety.copy()
    planned = _plan_execute_to_pose(safety, ori)
    if not planned:
        # The parallel fingers permit the same grasp rotated 180 degrees
        # about the approach axis; high fruit can require this wrist posture.
        rotation = Rotation.from_quat(ori[[1,2,3,0]])*Rotation.from_rotvec([0.,0.,np.pi])
        alternative = rotation.as_quat()[[3,0,1,2]]
        alternative_offset = _quat_rotate(alternative, _S["pads_local"])
        alternative_safety = t_pos-0.18*app_dir-alternative_offset
        if _plan_execute_to_pose(alternative_safety, alternative):
            ori = alternative
            safety = alternative_safety
            _S["pads_offset"] = alternative_offset
            tgt = t_pos-_STANDOFF*app_dir-alternative_offset
            _S["cur"].update(ori=ori, safety=safety.copy())
            planned = True
    if not planned:
        frontal = np.array([1.,0.,0.])
        for closing_axis in (np.array([0.,-1.,0.]), np.array([0.,1.,0.])):
            matrix = np.column_stack((np.cross(closing_axis,frontal),closing_axis,frontal))
            candidate = Rotation.from_matrix(matrix).as_quat()[[3,0,1,2]]
            offset = _quat_rotate(candidate, _S["pads_local"])
            candidate_safety = t_pos-0.18*frontal-offset
            if _plan_execute_to_pose(candidate_safety,candidate):
                app_dir, ori, safety = frontal, candidate, candidate_safety
                _S["pads_offset"] = offset
                tgt = t_pos-_STANDOFF*app_dir-offset
                _S["cur"].update(app_dir=app_dir, ori=ori, safety=safety.copy())
                planned = True
                break
    if not planned:
        raise RuntimeError("APPROACH: no path to pre-grasp")
    _S["insertion_trace"] = [_S["art"].get_dof_position_targets(dof_indices=_S["arm_idx"]).numpy().flatten().copy()]
    _S["record_insertion"] = True
    _linear_to(tgt, ori)
    err = float(np.linalg.norm(tgt-_ee_tool_world()))
    if err > 0.015:
        if not _plan_execute_to_pose(tgt, ori):
            raise RuntimeError(f"APPROACH: did not converge ({err*1000:.1f} mm)")
        err = float(np.linalg.norm(tgt - _ee_tool_world()))
    if err > 0.015:
        raise RuntimeError(f"APPROACH: final error {err*1000:.1f} mm")
    _grip(True)
    _S["approach_q"] = _S["art"].get_dof_positions(dof_indices=_S["arm_idx"]).numpy().flatten().copy()
    return {"sector": sector, "tomato": [round(float(v), 4) for v in t_pos],
            "standoff_err_mm": round(err * 1000, 1)}


def catch(chunk_iters=7):
    """Insert along the approach axis and servo toward the tracked fruit."""
    name = _S["cur"]["name"]
    t_pos, radius = _fruit_live(name)
    app_dir, ori = _S["cur"]["app_dir"], _S["cur"]["ori"]
    st = _S.setdefault("cs", {"it": 0, "hist": [], "done": False, "err": None, "fr": radius})
    st["fr"] = radius
    if st["it"] == 0:
        _linear_to(t_pos-0.03*app_dir-_S["pads_offset"], ori)
    integral = st.setdefault("integral", np.zeros(3))
    logs = []
    for _ in range(chunk_iters):
        t_pos, radius = _fruit_live(name)
        st["it"] += 1
        for _step in range(25):
            t_pos, radius = _fruit_live(name)
            error = t_pos-_pads_center()
            integral[:] = np.clip(integral + error*SimulationManager.get_physics_dt(), -0.005, 0.005)
            previous = st.get("previous_error", error)
            derivative = (error-previous)/SimulationManager.get_physics_dt()
            correction = np.clip(0.05*integral+0.005*derivative, -0.001, 0.001)
            st["previous_error"] = error
            _servo_step(t_pos-_S["pads_offset"]+correction, ori)
        pads_err = float(np.linalg.norm(np.array(t_pos, dtype=float) - _pads_center()))
        st["err"] = pads_err
        st["hist"].append(pads_err)
        logs.append(f"it{st['it']}:{pads_err*1000:.1f}mm")
        if pads_err <= _TOL_CATCH:
            st["done"] = True
            break
        if st["it"] >= _MAX_CATCH_ITERS:
            break
    stalled = (not st["done"] and len(st["hist"]) >= _STALL_WINDOW
               and (st["hist"][-_STALL_WINDOW] - st["hist"][-1]) < _STALL_MIN_IMPROVEMENT)
    return {"logs": logs, "done": st["done"], "it": st["it"],
            "err_mm": round(st["err"] * 1000, 1), "stalled": bool(stalled)}


def catch_plan(max_rounds=2):
    """Apply a final Cartesian correction within the same IK branch."""
    name = _S["cur"]["name"]
    t_pos, radius = _fruit_live(name)
    ori = _S["cur"]["ori"]
    result = {"planned": False}
    for _ in range(max_rounds):
        tgt = t_pos - (radius * 0.10) * _S["cur"]["app_dir"] - _S["pads_offset"]
        _linear_to(tgt, ori, speed=0.015)
        _updates(10)
        result = {"planned": True}
    pads_err = float(np.linalg.norm(np.array(t_pos, dtype=float) - _pads_center()))
    st = _S.setdefault("cs", {"it": 0, "hist": [], "done": False, "err": None, "fr": radius})
    st.update({"err": pads_err, "fr": radius, "done": pads_err <= _TOL_CATCH})
    result.update({"err_mm": round(pads_err * 1000, 1), "done": st["done"]})
    return result


def pull_back():
    """Retrace the insertion to retry from the pre-grasp pose."""
    name = _S["cur"]["name"]
    t_pos, _ = _fruit_live(name)
    app_dir, ori = _S["cur"]["app_dir"], _S["cur"]["ori"]
    _S["record_insertion"] = False
    for command in reversed(_S["insertion_trace"]):
        _S["art"].set_dof_position_targets(positions=command, dof_indices=_S["arm_idx"])
        _updates(1)
    _updates(30)
    if np.linalg.norm(_ee_tool_world()-_S["cur"]["safety"]) > 0.01:
        raise RuntimeError("RETRY: did not reach pre-grasp")
    _S["insertion_trace"] = [_S["art"].get_dof_position_targets(dof_indices=_S["arm_idx"]).numpy().flatten().copy()]
    _S["record_insertion"] = True
    _S["cs"] = {"it": 0, "hist": [], "done": False, "err": None, "fr": _S["cs"]["fr"]}
    return True


def finish(require_hold=True):
    """Close, retract, verify retention, transport to the basket and return home."""
    name = _S["cur"]["name"]
    radius = _S["cs"]["fr"]
    if not _S["cs"].get("done"):
        raise RuntimeError("CLOSE: alignment did not converge")
    fruit_before = _fruit_live(name)[0].copy()
    _grip(False, gap=0.001)
    _updates(45)
    palm_now = _ee_tool_world()
    app_dir, ori = _S["cur"]["app_dir"], _S["cur"]["ori"]
    # Reverse the verified Cartesian insertion in joint space. This preserves
    # its IK branch, instead of resolving redundancy differently on extraction.
    _S["record_insertion"] = False
    retract_insertion(palm_now)
    fruit = _fruit_live(name)[0]
    held = (float(np.linalg.norm(fruit - _pads_center())) < 0.025
            and float(np.linalg.norm(fruit-fruit_before)) > 0.13)
    if require_hold and not held:
        abort_home()
        return {"fruit": [round(float(v), 4) for v in fruit], "in_basket": False,
                "planned": False, "grasped": False}
    bp, bd = _S["basket_pos"], _S["basket_dim"]
    above = np.array([bp[0], bp[1], bp[2] + bd[2] / 2.0 + 0.12])
    transport_trace = transport(above, ori)
    if np.linalg.norm(_fruit_live(name)[0]-_pads_center()) > 0.025:
        raise RuntimeError("TRANSPORT: fruit lost before release")
    _grip(True)
    _updates(180)
    fruit = _fruit_live(name)[0]
    in_basket = (abs(fruit[0] - bp[0]) < bd[0] / 2.0 - 0.02
                 and abs(fruit[1] - bp[1]) < bd[1] / 2.0 - 0.02
                 and 0.01 < fruit[2] < bp[2] + bd[2] / 2.0 + 0.06)
    return_empty(transport_trace)
    return {"fruit": [round(float(v), 4) for v in fruit], "in_basket": bool(in_basket),
            "planned": True, "grasped": True}


def retract_insertion(palm_now):
    _S["record_insertion"] = False
    trace = _S["insertion_trace"]
    start = palm_now.copy()
    end = _S["cur"]["safety"]
    vector = end-start
    for command in reversed(trace):
        _S["art"].set_dof_position_targets(positions=command, dof_indices=_S["arm_idx"])
        _updates(1)
        actual = _ee_tool_world()
        fraction = np.clip(np.dot(actual-start,vector)/max(np.dot(vector,vector),1e-12),0,1)
        if np.linalg.norm(actual-start-fraction*vector) > 0.012:
            raise RuntimeError("RETRACT: reverse path deviation")
    _updates(30)
    if np.linalg.norm(_ee_tool_world()-end) > 0.01:
        raise RuntimeError("RETRACT: did not reach pre-grasp")


def transport(above, ori):
    # Point the hand from the robot toward the basket; preserving a lateral
    # harvest orientation can put the palm beyond Panda's reachable workspace.
    direction = above-np.asarray(_stage_robot_base())
    direction[2] = 0.
    direction /= np.linalg.norm(direction)
    closing = np.cross(direction, [0.,0.,1.])
    drop_xyzw = Rotation.from_matrix(np.column_stack((np.cross(closing,direction),closing,direction))).as_quat()
    drop_ori = drop_xyzw[[3,0,1,2]]
    drop_offset = _quat_rotate(drop_ori, _S["pads_local"])
    planned = False
    for candidate in (ori, drop_ori, np.array([0.,1.,0.,0.])):
        candidate_offset = _quat_rotate(candidate, _S["pads_local"])
        if _plan_execute_to_pose(above-candidate_offset, candidate):
            planned = True
            break
    if not planned:
        raise RuntimeError("TRANSPORT: no path to basket")
    return _S["last_trajectory_trace"]


def return_empty(transport_trace):
    # Retrace the feasible transport with the empty gripper. A fixed vertical
    # exit can hit wrist limits; replanning at the rim can start in collision.
    for command in reversed(transport_trace):
        _S["art"].set_dof_position_targets(positions=command, dof_indices=_S["arm_idx"])
        _updates(1)
    _updates(30)
    art = _S["art"]
    q_now = art.get_dof_positions(dof_indices=_S["arm_idx"]).numpy().flatten().astype(np.float64)
    q_home_arm = np.asarray(_S["q_home"])[_S["arm_idx"]].astype(np.float64)
    _S["wb"].synchronize_transforms()
    path = _S["planner"].plan_to_cspace_target(q_now, q_home_arm)
    if path is None:
        raise RuntimeError("HOME: no return path")
    traj = path.to_minimal_time_joint_trajectory(
        max_velocities=np.array([2.0] * 7), max_accelerations=np.array([2.0] * 7),
        robot_joint_space=_S["dof_names"], active_joints=_S["cfg"].controlled_joint_names)
    if traj is None or not _run_trajectory(traj):
        raise RuntimeError("HOME: did not converge")
    _S["reset_done"] = False


def abort_home():
    _grip(True)
    art = _S["art"]
    q_now = art.get_dof_positions(dof_indices=_S["arm_idx"]).numpy().flatten().astype(np.float64)
    q_home_arm = np.asarray(_S["q_home"])[_S["arm_idx"]].astype(np.float64)
    _S["wb"].synchronize_transforms()
    path = _S["planner"].plan_to_cspace_target(q_now, q_home_arm)
    if path is not None:
        traj = path.to_minimal_time_joint_trajectory(
            max_velocities=np.array([2.0] * 7), max_accelerations=np.array([2.0] * 7),
            robot_joint_space=_S["dof_names"], active_joints=_S["cfg"].controlled_joint_names)
        if traj is not None:
            _run_trajectory(traj)
    _S["reset_done"] = False
    return True


def final_positions():
    out = []
    for t in _S["targets"]:
        p = _fruit_live(t["name"])[0]
        out.append(f"{t['name']}: [{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}]")
    return out


def in_basket(name):
    point, radius = _fruit_live(name)
    center, dims = _S["basket_pos"], _S["basket_dim"]
    linear, _ = _S["fruits"][name][0].get_velocities()
    return bool(np.all(np.abs(point[:2]-center[:2])+radius < dims[:2]/2)
                and center[2]-dims[2]/2 < point[2] < center[2]+dims[2]/2
                and np.linalg.norm(linear.numpy()[0]) < 0.05)
