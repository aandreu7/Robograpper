"""Simulator ground truth about the fruit.

Used only to label training data, to run the perception oracle of the privileged
mode, and to audit an episode. The harvest policy never imports this module.
"""
import numpy as np
from pxr import UsdGeom

from cumotion_harvest import _prim_bbox_center_dims, _quat_rotate, _stage


def _tomatoes(env_idx=0):
    return _stage().GetPrimAtPath(f"/World/Env_{env_idx}/Pot/Plant/Tomatoes").GetChildren()


def fruit_names(env_idx=0):
    return [group.GetName() for group in _tomatoes(env_idx)]


def fruit_center(name, env_idx=0):
    """Current world-frame centre of one fruit (rigid-body pose + mesh offset)."""
    from isaacsim.core.experimental.prims import RigidPrim
    path = f"/World/Env_{env_idx}/Pot/Plant/Tomatoes/{name}"
    mesh = _stage().GetPrimAtPath(path + "/Fruit")
    local = UsdGeom.Xformable(mesh).GetLocalTransformation().ExtractTranslation()
    p, q = RigidPrim(path).get_world_poses()
    return p.numpy()[0] + _quat_rotate(q.numpy()[0], np.array(local))


def fruit_states(env_idx=0):
    """Per fruit: (world centre, radius, linear speed, at rest inside the basket)."""
    from isaacsim.core.experimental.prims import RigidPrim
    scope = f"/World/Env_{env_idx}"
    bp, bd = _prim_bbox_center_dims(_stage().GetPrimAtPath(scope + "/HarvestBasket"))
    states = {}
    for group in _tomatoes(env_idx):
        name = group.GetName()
        point = fruit_center(name, env_idx)
        vertices = np.asarray(UsdGeom.Mesh(_stage().GetPrimAtPath(f"{group.GetPath()}/Fruit")).GetPointsAttr().Get())
        radius = float(np.max(np.ptp(vertices, axis=0))/2)
        v, _ = RigidPrim(str(group.GetPath())).get_velocities()
        speed = float(np.linalg.norm(v.numpy()[0]))
        inside = bool(np.all(np.abs(point[:2]-bp[:2])+radius < bd[:2]/2)
                      and abs(point[2]-bp[2]) < bd[2]/2 and speed < .05)
        states[name] = (point, radius, speed, inside)
    return states
