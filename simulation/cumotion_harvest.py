"""Franka Panda primitives for the harvest policy in Isaac Sim.

Physics stepping, forward kinematics, gripper commands, joint-trajectory execution,
damped differential IK along Cartesian segments and the cuMotion planner objects.
This module holds no fruit state: fruit positions reach the policy only through
the perception interface in visual_harvest.py.
"""

import numpy as np
import omni.timeline
import omni.usd
from scipy.spatial.transform import Rotation
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Usd, UsdGeom

from isaacsim.robot_motion.cumotion import (  # noqa: F401  (re-exported for the policy)
    CumotionWorldInterface,
    GraphBasedMotionPlanner,
    load_cumotion_supported_robot,
)
from isaacsim.robot_motion.experimental.motion_generation import (  # noqa: F401
    ObstacleStrategy,
    TrackableApi,
    WorldBinding,
)

_S = {}
_DT = 1.0 / 60.0
# Panda CAD: finger frame 58.4 mm beyond the hand frame, pad centre another 30 mm.
_PADS_LOCAL = np.array([0., 0., .0884])


def _updates(n):
    """Advance physics by n steps, calling the optional recording hook after each."""
    for _ in range(n):
        SimulationManager.step(update_fabric=SimulationManager.is_fabric_enabled())
        if "record_step" in _S:
            _S["record_step"]()


def _stage():
    return omni.usd.get_context().get_stage()


def _prim_bbox_center_dims(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo, hi = np.array(r.GetMin(), dtype=float), np.array(r.GetMax(), dtype=float)
    return (lo + hi) / 2.0, hi - lo


def _quat_rotate(q_wxyz, v):
    w, x, y, z = q_wxyz
    uv = np.cross([x, y, z], v)
    uuv = np.cross([x, y, z], uv)
    return v + 2.0 * (w * uv + uuv)


def setup(env_idx=0, robot_name="Franka_Front"):
    """Initialize the articulation, gains, home pose and an empty cuMotion world."""
    _S.clear()
    robot_path = f"/World/Env_{env_idx}/{robot_name}"
    omni.timeline.get_timeline_interface().play()
    SimulationManager.initialize_physics()
    art = Articulation(robot_path)
    for _ in range(120):
        SimulationManager.step()
        try:
            if art.is_physics_tensor_entity_valid():
                break
        except Exception:
            pass
    else:
        raise RuntimeError("Physics tensors unavailable; check the timeline")

    dof_names = list(art.dof_names)
    finger_names = [n for n in dof_names if "finger" in n.lower()]
    arm_names = [n for n in dof_names if n not in finger_names]
    arm_idx = art.get_dof_indices(arm_names).numpy().flatten().astype(int).tolist()
    finger_idx = art.get_dof_indices(finger_names).numpy().flatten().astype(int).tolist()

    robot_cfg = load_cumotion_supported_robot("franka")
    art.set_dof_gains(stiffnesses=[10000.0]*7, dampings=[500.0]*7, dof_indices=arm_idx)
    # A valid home pose; several of the asset's zero joints are outside Panda's limits.
    home_arm = np.array([0., -1.3, 0., -2.87, 0., 2., 0.75])
    art.set_dof_positions(positions=home_arm, dof_indices=arm_idx)
    art.set_dof_position_targets(positions=home_arm, dof_indices=arm_idx)
    art.set_dof_velocities(velocities=np.zeros(7), dof_indices=arm_idx)
    _updates(60)

    world = WorldBinding(world_interface=CumotionWorldInterface(device="cpu"),
                         obstacle_strategy=ObstacleStrategy(), tracked_prims=[],
                         tracked_collision_api=TrackableApi.PHYSICS_COLLISION)
    world.initialize()
    world.get_world_interface().update_world_to_robot_root_transforms(poses=art.get_world_poses())
    site_space = robot_cfg.robot_description.tool_frame_names()
    tool_frame = "panda_hand" if "panda_hand" in site_space else site_space[0]
    planner = GraphBasedMotionPlanner(cumotion_robot=robot_cfg,
                                      cumotion_world_interface=world.get_world_interface(),
                                      tool_frame=tool_frame)
    _S.update({
        "art": art, "wb": world, "planner": planner, "cfg": robot_cfg, "tool": tool_frame,
        "dof_names": dof_names, "arm_names": arm_names, "finger_names": finger_names,
        "arm_idx": arm_idx, "finger_idx": finger_idx, "robot_path": robot_path,
        "q_home": art.get_dof_positions().numpy().flatten().astype(float),
        "pads_local": _PADS_LOCAL.copy(),
    })
    art.set_dof_max_efforts([20.0]*len(finger_idx), dof_indices=finger_idx)
    art.set_dof_gains(stiffnesses=[4000.0]*len(finger_idx), dampings=[80.0]*len(finger_idx),
                      dof_indices=finger_idx)
    _grip(True)
    _updates(10)
    return {"dofs": dof_names, "fingers": finger_names, "tool": tool_frame}


def _stage_robot_base():
    pos, _ = _S["art"].get_world_poses()
    return pos.numpy()[0]


def _tool_fk():
    """Palm pose in world coordinates from joint encoders and Panda kinematics."""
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


def _apply_desired(desired):
    pos = desired.joints.positions.numpy().flatten()
    idx = desired.joints.position_indices.numpy().flatten().astype(int).tolist()
    arm_pos, arm_dof = [], []
    for p, i in zip(pos, idx):
        if _S["dof_names"][i] in _S["arm_names"]:
            arm_pos.append(float(p))
            arm_dof.append(int(i))
    if arm_pos:
        _S["art"].set_dof_position_targets(positions=np.array(arm_pos), dof_indices=arm_dof)


def _grip(open_it, gap=None):
    v = 0.04 if open_it else max(0.005, min(0.04, (gap or 0.02) / 2.0))
    _S["art"].set_dof_position_targets(positions=np.array([v] * len(_S["finger_idx"])),
                                       dof_indices=_S["finger_idx"])
    _updates(15)


def approach_direction(point):
    """Horizontal direction from the fitted canopy axis towards the plant centre."""
    direction = np.array([_S["stake_pos"][0]-point[0], _S["stake_pos"][1]-point[1], 0.0])
    return direction / np.linalg.norm(direction)


def _run_trajectory(traj, timeout_s=30.0):
    """Execute a joint trajectory, keeping its commanded joint targets for reversal."""
    art = _S["art"]
    trace = [art.get_dof_position_targets(dof_indices=_S["arm_idx"]).numpy().flatten().copy()]
    _S["last_trajectory_trace"] = trace
    t, steps = 0.0, 0
    while t <= traj.duration and steps * _DT < timeout_s:
        target = traj.get_target_state(t)
        if target is not None and target.joints.positions is not None:
            _apply_desired(target)
        _updates(1)
        trace.append(art.get_dof_position_targets(dof_indices=_S["arm_idx"]).numpy().flatten().copy())
        t += _DT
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
    measured = art.get_dof_positions().numpy().flatten()
    wanted = final.joints.positions.numpy().flatten()
    return all(abs(measured[_S["dof_names"].index(n)] - p) < 0.025
               for n, p in zip(final.joints.position_names, wanted) if n in _S["arm_names"])


def _servo_step(position, orientation):
    """Damped differential IK at the encoder-estimated palm, with joint step limits."""
    art = _S["art"]
    position_now, actual = _tool_fk()
    joints = art.get_dof_positions(dof_indices=_S["arm_idx"]).numpy().flatten().astype(float)
    local = np.asarray(_S["cfg"].kinematics.jacobian(joints, _S["tool"]))
    _, quat = art.get_world_poses()
    base_rotation = Rotation.from_quat(quat.numpy()[0][[1, 2, 3, 0]]).as_matrix()
    matrix = np.vstack((base_rotation @ local[:3], base_rotation @ local[3:]))
    goal = Rotation.from_quat(np.asarray(orientation)[[1, 2, 3, 0]])
    error = np.r_[np.asarray(position)-position_now, (goal*actual.inv()).as_rotvec()]
    error[:3] = np.clip(error[:3], -0.003, 0.003)
    error[3:] = np.clip(error[3:], -0.025, 0.025)
    delta = matrix.T @ np.linalg.solve(matrix@matrix.T + 0.0004*np.eye(6), error)
    art.set_dof_position_targets(positions=joints+np.clip(delta, -0.015, 0.015), dof_indices=_S["arm_idx"])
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


def retract_insertion(palm_now):
    """Replay the recorded insertion backwards in joint space, checking the path."""
    _S["record_insertion"] = False
    start = palm_now.copy()
    end = _S["cur"]["safety"]
    vector = end-start
    for command in reversed(_S["insertion_trace"]):
        _S["art"].set_dof_position_targets(positions=command, dof_indices=_S["arm_idx"])
        _updates(1)
        actual = _ee_tool_world()
        fraction = np.clip(np.dot(actual-start, vector)/max(np.dot(vector, vector), 1e-12), 0, 1)
        if np.linalg.norm(actual-start-fraction*vector) > 0.012:
            raise RuntimeError("RETRACT: reverse path deviation")
    _updates(30)
    if np.linalg.norm(_ee_tool_world()-end) > 0.01:
        raise RuntimeError("RETRACT: did not reach pre-grasp")


def abort_home():
    """Open the gripper and plan back to the home configuration."""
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
    return True
