"""Online harvest policy.

The policy receives fruit positions only through ``cameras.observe()``. With
``Cameras`` these come from calibrated RGB-D perception; the privileged mode in
validation/compare_picking.py swaps in an oracle with the same interface.
"""
import numpy as np
import omni.replicator.core as rep
import omni.usd
import warp as wp
from pxr import Usd, UsdGeom
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from harvest_centers import fuse, image_proposals, load_models


class Cameras:
    VIEWS = {"right": "FixedOverviewRGBD", "left": "FixedOppositeRGBD"}

    def __init__(self, models, views=("right", "left")):
        self.models = load_models(models)
        self.sensors = []
        rep.orchestrator.set_capture_on_play(False)
        stage = omni.usd.get_context().get_stage()
        for side in views:
            name = self.VIEWS[side]
            path = "/World/Env_0/" + name
            cam = UsdGeom.Camera.Get(stage, path)
            cam.GetPrim().GetAttribute("omni:sensor:tickRate").Set(0.)
            f = cam.GetFocalLengthAttr().Get()
            k = np.array([[480*f/cam.GetHorizontalApertureAttr().Get(), 0, 240],
                          [0, 360*f/cam.GetVerticalApertureAttr().Get(), 180], [0, 0, 1]])
            pose = np.asarray(cam.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T @ np.diag([1,-1,-1,1])
            product = rep.create.render_product(path, (480, 360), force_new=True)
            rgb, depth = [rep.AnnotatorRegistry.get_annotator(s) for s in ("rgb", "distance_to_image_plane")]
            for a in (rgb, depth):
                a.attach(product)
            self.sensors.append((side, product, rgb, depth, k, pose))

    def observe(self):
        for _ in range(5):
            rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=False)
            views = []
            for side, _, rgb, depth, k, pose in self.sensors:
                color, z = np.asarray(rgb.get_data()), np.asarray(depth.get_data()).squeeze()
                if color.shape[:2] != (360, 480) or z.shape != (360, 480) or not np.isfinite(z).any():
                    break
                views.append((side, image_proposals(color[..., 2::-1], z, k, pose)))
            if len(views) == len(self.sensors):
                return fuse(views, self.models)
        raise RuntimeError("RGB-D frames unavailable")

    def close(self):
        for _, product, rgb, depth, _, _ in self.sensors:
            rgb.detach()
            depth.detach()
            product.destroy()


def nearest_detection(cameras, target):
    observed = [np.array(d["world_m"]) for d in cameras.observe()]
    near = sorted((p for p in observed if np.linalg.norm(p-target) < .035),
                  key=lambda p: np.linalg.norm(p-target))
    # Do not switch to a different tomato when the gripper occludes both views.
    return near[0] if near else target


def configuration(robot, pads, rotation, seed):
    """Bounded IK from encoders and Panda kinematics, in the calibrated base frame."""
    s = robot._S
    kin = s["cfg"].kinematics
    bp, bq = s["art"].get_world_poses()
    base = Rotation.from_quat(bq.numpy()[0][[1, 2, 3, 0]])
    goal = base.inv()*rotation
    position = base.inv().apply(pads-bp.numpy()[0])-goal.apply(s["pads_local"])
    limits = [kin.cspace_coord_limits(i) for i in range(len(seed))]
    lo, hi = np.array([a.lower+.02 for a in limits]), np.array([a.upper-.02 for a in limits])
    def residual(q):
        fk = kin.pose(q, s["tool"])
        actual = Rotation.from_matrix(np.array(fk.rotation.matrix()))
        return np.r_[np.array(fk.translation)-position, .25*(actual*goal.inv()).as_rotvec(), .001*(q-seed)]
    q = least_squares(residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=60).x
    if np.linalg.norm(residual(q)[:6]) < .002:
        return q


def plan_joints(robot, q):
    s = robot._S
    now = s["art"].get_dof_positions(dof_indices=s["arm_idx"]).numpy().flatten().astype(float)
    path = s["planner"].plan_to_cspace_target(now, q)
    if path is not None:
        traj = path.to_minimal_time_joint_trajectory(max_velocities=np.full(7, 1.5),
            max_accelerations=np.full(7, 1.5), robot_joint_space=s["dof_names"],
            active_joints=s["cfg"].controlled_joint_names)
        if traj is not None and robot._run_trajectory(traj):
            return s["last_trajectory_trace"].copy()


def reverse(robot, trace):
    s = robot._S
    for q in reversed(trace):
        s["art"].set_dof_position_targets(positions=q, dof_indices=s["arm_idx"])
        robot._updates(1)
    robot._updates(45)


def unload(robot, drop, seed):
    """Approach the basket from above, then retrace with the fingers open."""
    s = robot._S
    heading = drop-robot._stage_robot_base()
    heading[2] = 0.
    heading /= np.linalg.norm(heading)
    lateral = np.cross(heading, [0, 0, 1])
    for pitch in (-.85, -1.35, -.45, 0.):
        direction = heading*np.cos(pitch)+np.array([0, 0, np.sin(pitch)])
        for closing in (lateral, -lateral):
            rot = Rotation.from_matrix(np.column_stack((np.cross(closing, direction), closing, direction)))
            q = configuration(robot, drop, rot, seed)
            if q is None:
                continue
            trace = plan_joints(robot, q)
            if trace is None:
                continue
            hand, measured_rotation = robot._tool_fk()
            if np.linalg.norm(hand+measured_rotation.apply(s["pads_local"])-drop) > .015:
                reverse(robot, trace)
                continue
            held = s["art"].get_dof_positions(dof_indices=s["finger_idx"]).numpy().sum() >= .014
            robot._grip(True)
            robot._updates(180)
            reverse(robot, trace)
            return "released" if held else "empty_at_basket"
    raise RuntimeError("TRANSPORT: no feasible overhead drop")


def grasp(robot, cameras, target, drop, retry, refine=True):
    s = robot._S
    seed = s["q_home"][s["arm_idx"]]
    radial = robot.approach_direction(target)
    # Check IK along the whole insertion before moving, including wrist limits.
    entry = None
    for pitch in (0., -.32, .32):
        for angle in ((.45, -.45, 0., .90, -.90) if retry else (0., .45, -.45, .90, -.90)):
            direction = Rotation.from_rotvec([0, 0, angle]).apply(radial)
            direction = np.r_[direction[:2]*np.cos(pitch), np.sin(pitch)]
            lateral = np.cross(direction, [0, 0, 1])
            lateral /= np.linalg.norm(lateral)
            for closing in (lateral, -lateral):
                rot = Rotation.from_matrix(np.column_stack((np.cross(closing, direction), closing, direction)))
                safety = target-.16*direction
                q = configuration(robot, safety, rot, seed)
                if q is None or configuration(robot, target, rot, q) is None:
                    continue
                entry = plan_joints(robot, q)
                if entry is not None:
                    break
            if entry is not None:
                break
        if entry is not None:
            break
    if entry is None:
        raise RuntimeError("no feasible insertion")
    ori = rot.as_quat()[[3, 0, 1, 2]]
    offset = rot.apply(s["pads_local"])
    s["cur"] = {"safety": safety-offset}
    s["record_insertion"] = True
    s["insertion_trace"] = [s["art"].get_dof_position_targets(dof_indices=s["arm_idx"]).numpy().flatten()]
    # Closed-loop refinement: re-observe the fruit before each insertion segment.
    if refine:
        target = nearest_detection(cameras, target)
    robot._linear_to(target-.030*direction-offset, ori)
    if refine:
        target = nearest_detection(cameras, target)
    robot._linear_to(target-offset, ori, speed=.015)
    robot._grip(False, gap=.001)
    robot._updates(45)
    robot.retract_insertion(robot._ee_tool_world())
    reverse(robot, entry)
    def aperture():
        return float(s["art"].get_dof_positions(dof_indices=s["finger_idx"]).numpy().sum())
    if aperture() < .014:
        robot.abort_home()
        return "empty_after_retract"
    return unload(robot, drop, seed)


def planning_scene(robot, other_fruit, axis):
    """Create collision proxies directly in planner memory from RGB-D estimates."""
    s = robot._S
    wi = robot.CumotionWorldInterface(device="cpu")
    binding = robot.WorldBinding(world_interface=wi, obstacle_strategy=robot.ObstacleStrategy(),
                                 tracked_prims=[], tracked_collision_api=robot.TrackableApi.PHYSICS_COLLISION)
    binding.initialize()
    # A thin column through the fitted canopy also keeps the arm outside the stem.
    positions = [*other_fruit, *([*axis, z] for z in np.arange(.15, .96, .04))]
    n = len(positions)
    def array(a):
        return wp.array(np.asarray(a, dtype=np.float32), dtype=wp.float32)
    wi.add_spheres([f"/Estimated/p{i}" for i in range(n)], array([.024]*n), array(np.ones((n, 3))),
                   array(np.zeros(n)), (array(positions), array(np.tile([1, 0, 0, 0], (n, 1)))),
                   wp.array(np.ones(n, dtype=bool), dtype=wp.bool))
    wi.update_world_to_robot_root_transforms(poses=s["art"].get_world_poses())
    s["wb"] = binding
    s["planner"] = robot.GraphBasedMotionPlanner(cumotion_robot=s["cfg"], cumotion_world_interface=wi,
                                                 tool_frame=s["tool"])


def harvest(robot, cameras, drop, on_attempt=None, refine=True):
    history = []
    attempted = []
    base = robot._stage_robot_base()
    for _ in range(32):
        seen = cameras.observe()
        candidates = [np.array(d["world_m"]) for d in seen if d["score"] >= .5]
        candidates = [p for p in candidates if np.linalg.norm(p[:2]-drop[:2]) > .19
                      and .16 < p[2]-base[2] < 1.1 and np.linalg.norm(p-base) < 1.1]
        if not attempted and candidates:
            # Fit the horizontal centre of the canopy to the observed fruit ring.
            xy = np.array(candidates)[:, :2]
            mat = np.c_[2*xy, np.ones(len(xy))]
            axis = np.linalg.lstsq(mat, (xy*xy).sum(axis=1), rcond=None)[0][:2]
            if len(xy) < 3 or np.linalg.norm(axis-xy.mean(0)) > .2:
                axis = xy.mean(0)+[.06, 0.]
            robot._S["stake_pos"] = axis
        # A visible tomato can be retried after other fruit are cleared.
        eligible = [(sum(np.linalg.norm(p-q) < .035 for q in attempted), np.linalg.norm(p-base), p)
                    for p in candidates]
        if not eligible:
            break
        tries, _, target = min(eligible, key=lambda item: item[:2])
        if tries >= 2:
            break
        attempted.append(target)
        planning_scene(robot, [p for p in candidates if np.linalg.norm(p-target) > .030], robot._S["stake_pos"])
        robot._S["record_insertion"] = False
        robot._S["insertion_trace"] = []
        try:
            outcome = grasp(robot, cameras, target, drop, retry=tries > 0, refine=refine)
        except RuntimeError as exc:
            outcome = str(exc)
            if outcome.startswith(("RETRACT", "TRANSPORT", "HOME")):
                history.append(dict(target=target.tolist(), outcome=outcome))
                break
            # Back out through already reached joint positions before replanning.
            robot._S["record_insertion"] = False
            for command in reversed(robot._S["insertion_trace"]):
                robot._S["art"].set_dof_position_targets(positions=command, dof_indices=robot._S["arm_idx"])
                robot._updates(1)
            robot._updates(45)
            robot.abort_home()
        history.append(dict(target=target.tolist(), outcome=outcome))
        print("ATTEMPT", history[-1], flush=True)
        if on_attempt is not None:
            on_attempt(history[-1])
    return history
