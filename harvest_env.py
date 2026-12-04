"""
===============================================================================
ENTORNO DE COSECHA DE TOMATES (ISAAC SIM 6.2 NATIVO)
===============================================================================
Orquesta el pipeline de cumotion_harvest sobre el escenario procedural:

  reset()       -> escena + setup del harvester
  harvest_all() -> por tomate: approach -> catch -> catch_plan -> finish,
                   con reintento ante estancamiento y salto ante inalcanzable
  estado final  -> posiciones de todos los frutos + veredicto por tomate

Uso:
  python harvest_env.py            # standalone (abre Isaac Sim solo)
  python harvest_env.py --field    # entorno de cultivo exterior
  # o desde Script Editor / extension con el stage ya abierto

Solo num_robots=1 en esta version (el trasero dual queda pendiente de validar
con el pipeline cuMotion).
===============================================================================
"""

import os
import sys
import time
import json
import numpy as np

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except Exception:
    script_dir = r"c:\Users\andre\Desktop\IsaacSim\IsaacSim_scripts"

log_file_path = os.path.join(script_dir, "harvest_log.txt")


class LoggerTee:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log_file = open(filepath, "w", encoding="utf-8")
        self.log_file.write(f"=== INICIO LOG DE COSECHA ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
        self.log_file.flush()

    def write(self, message):
        if self.terminal:
            try:
                self.terminal.write(message)
            except Exception:
                pass
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        if self.terminal:
            try:
                self.terminal.flush()
            except Exception:
                pass
        self.log_file.flush()


simulation_app = None
if __name__ == "__main__":
    try:
        import omni.kit.app
        # Importar omni.kit.app no implica que este proceso sea ya un Kit.
        # En el python.bat externo, get_app() puede lanzar si no existe la
        # interfaz IApp en este proceso; en ese caso hay que crear SimulationApp.
        try:
            _kit_app = omni.kit.app.get_app()
            _already_running = _kit_app is not None and _kit_app.is_running()
        except Exception:
            _already_running = False
    except ImportError:
        _already_running = False
    if not _already_running:
        from isaacsim import SimulationApp
        simulation_app = SimulationApp({"headless": False, "extra_args": [
            # Isaac Sim documenta una pantalla negra del viewport en Windows
            # con el backend RTX; Vulkan evita ese fallo en el arranque GUI.
            "--vulkan",
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
        ]})

import omni.usd
import omni.timeline
from pxr import Gf, UsdGeom, UsdLux

import importlib.util


def _load_script_module(module_name, file_basename):
    if module_name in sys.modules:
        del sys.modules[module_name]
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except Exception:
        script_dir = r"c:\Users\andre\Desktop\IsaacSim\IsaacSim_scripts"
    file_path = os.path.join(script_dir, file_basename)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    # Kit's fast importer may retain stale bytecode after a script is edited.
    with open(file_path, encoding="utf-8") as source:
        exec(compile(source.read(), file_path, "exec"), mod.__dict__)
    return mod


generate_tomato_plant = _load_script_module("generate_tomato_plant", "generate_tomato_plant.py")
cumotion_harvest = _load_script_module("cumotion_harvest", "cumotion_harvest.py")

from isaacsim.storage.native import get_assets_root_path


class TomatoHarvestEnv:
    """Entorno de cosecha 6.2: Panda + cuMotion + servo de yemas."""

    def __init__(self, env_origin=np.array([0.0, 0.0, 0.0]), num_robots=1, env_idx=0,
                 robot_distance_x=0.55, field_seed=None, separate_field_fruits=False,
                 plant_sample=None, field_slot=None):
        if num_robots != 1:
            raise ValueError("num_robots=2 pendiente de validar con cuMotion (usa 1).")
        self.env_origin = np.array(env_origin, dtype=float)
        self.num_robots = num_robots
        self.env_idx = env_idx
        self.robot_distance_x = robot_distance_x
        self.field_seed = field_seed
        self.separate_field_fruits = separate_field_fruits
        self.plant_sample = plant_sample
        self.field_slot = field_slot
        self.simulation_app = simulation_app
        self.stage = None
        self.report = []

    def reset(self):
        print(f"[TomatoHarvestEnv {self.env_idx}] Generando escena + harvester cuMotion...")
        self._ensure_physx()
        from isaacsim.core.experimental.utils import stage as stage_utils
        try:
            stage_utils.create_new_stage()
        except Exception:
            pass
        gf_origin = Gf.Vec3d(float(self.env_origin[0]), float(self.env_origin[1]), float(self.env_origin[2]))
        root = get_assets_root_path()
        generate_tomato_plant.robot_distance_x = self.robot_distance_x
        generate_tomato_plant.output_usd_path = None
        generate_tomato_plant.create_procedural_tomato_plant(
            env_origin=gf_origin, env_idx=self.env_idx, num_robots=self.num_robots, plant_sample=self.plant_sample,
            robot_usd_url=root + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda")
        self._anchor_field_plant()
        info = cumotion_harvest.setup(env_idx=self.env_idx)
        self._add_wrist_camera()
        self._add_overview_camera()
        if self.field_seed is not None:
            self._add_overview_camera(opposite=True)
        self._add_field()
        print(f"[TomatoHarvestEnv] {len(info['targets'])} tomates | tool={info['tool']} "
              f"| offset palma-yemas={info['pads_offset_mm']} mm")
        return info

    def _add_wrist_camera(self):
        """Attach a live RGB-D sensor to Panda's hand; keep the arm idle."""
        from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
        stage = omni.usd.get_context().get_stage()
        mount = f"/World/Env_{self.env_idx}/Franka_Front/panda_hand"
        cam_path = mount + "/WristRGBD"
        # Parent the sensor to the hand so it follows the wrist. The local
        # optical axis (-Z) points forward from the palm toward the plant.
        # Render off-screen as a sensor product; 12 Hz limits GPU work while
        # keeping observations frequent enough for the upcoming visual servo.
        cam = RtxCamera(cam_path, tick_rate=12.0)
        optics = UsdGeom.Camera(stage.GetPrimAtPath(cam_path))
        optics.CreateFocalLengthAttr().Set(18.0)
        optics.CreateHorizontalApertureAttr().Set(24.0)
        optics.CreateVerticalApertureAttr().Set(18.0)
        cam.camera.set_clipping_ranges(0.02, 3.0)
        cam_xf = UsdGeom.Xformable(stage.GetPrimAtPath(cam_path))
        cam_xf.ClearXformOpOrder()
        # Fixed bracket calibrated once in the neutral pose; no target tracking.
        p, q = cumotion_harvest._S["hand_body"].get_world_poses()
        p, q = p.numpy()[0], q.numpy()[0]
        hand = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*q[1:].astype(float))))
        hand.SetTranslateOnly(Gf.Vec3d(*p.astype(float)))
        eye = hand.Transform(Gf.Vec3d(0.0, 0.075, 0.025))
        target = Gf.Vec3d(0, 0, 0.67) + Gf.Vec3d(*self.env_origin.tolist())
        view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
        cam_xf.AddTransformOp().Set(view.GetInverse() * hand.GetInverse())
        self.wrist_camera = cam
        self.wrist_sensor = CameraSensor(cam, resolution=(240, 320),
            annotators=["rgb", "distance_to_image_plane"])
        # A stable studio light makes both the GUI view and camera feed legible.
        dome = UsdLux.DomeLight.Define(stage, "/World/HarvestDomeLight")
        dome.CreateIntensityAttr().Set(500.0)
        key = UsdLux.DistantLight.Define(stage, "/World/HarvestKeyLight")
        key.CreateIntensityAttr().Set(1200.0)
        UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45, 25, 0))

    def _add_overview_camera(self, opposite=False):
        """Fixed elevated oblique RGB-D view covering the whole plant canopy."""
        from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        name = "FixedOppositeRGBD" if opposite else "FixedOverviewRGBD"
        cam_path = f"/World/Env_{self.env_idx}/{name}"
        cam = RtxCamera(cam_path, tick_rate=5.0)
        prim = stage.GetPrimAtPath(cam_path)
        optics = UsdGeom.Camera(prim)
        # Tighter field of view keeps the fruit canopy large in the overview.
        optics.CreateFocalLengthAttr().Set(36.0)
        optics.CreateHorizontalApertureAttr().Set(24.0)
        optics.CreateVerticalApertureAttr().Set(18.0)
        cam.camera.set_clipping_ranges(0.05, 25.0 if self.field_seed is not None else 4.0)
        # Elevated three-quarter view from the robot-front side. This sees the
        # canopy and surrounding fruit distribution, while the wrist camera
        # handles close-range views. Off-axis placement reduces branch/robot
        # self-occlusion compared with a camera directly below the plant.
        eye_xy = (0.95, 1.25) if opposite else (-0.95, -1.25)
        eye = Gf.Vec3d(*eye_xy, 1.55) + Gf.Vec3d(*self.env_origin.tolist())
        target = Gf.Vec3d(0.0, 0.0, 0.58) + Gf.Vec3d(*self.env_origin.tolist())
        view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(view.GetInverse())
        sensor = CameraSensor(cam, resolution=(360, 480), annotators=["rgb", "distance_to_image_plane"])
        if opposite:
            self.opposite_camera, self.opposite_sensor = cam, sensor
        else:
            self.overview_camera, self.overview_sensor = cam, sensor

    def _anchor_field_plant(self):
        if self.field_seed is None:
            return
        from pxr import UsdPhysics

        stage = omni.usd.get_context().get_stage()
        root = f"/World/Env_{self.env_idx}/Pot"
        joint = UsdPhysics.FixedJoint.Get(stage, root + "/Plant/Joints/PotPlantJoint")
        joint.GetBody0Rel().SetTargets([])
        base = self.env_origin + np.array([0., 0., generate_tomato_plant.pot_height])
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*base.tolist()))
        for name in ("PotMesh", "PotRim", "Soil"):
            stage.RemovePrim(f"{root}/{name}")

    def _add_field(self):
        if self.field_seed is not None:
            from tomato_field import add_tomato_field
            stage = omni.usd.get_context().get_stage()
            add_tomato_field(stage, seed=self.field_seed, origin=self.env_origin,
                             separate_fruits=self.separate_field_fruits, target_slot=self.field_slot)
            if self.plant_sample is not None:
                rng = np.random.default_rng(self.plant_sample[0])
                sun = UsdLux.DistantLight.Get(stage, "/World/HarvestKeyLight")
                sun.CreateIntensityAttr().Set(float(rng.uniform(1100., 2000.)))
                sun.CreateAngleAttr().Set(float(rng.uniform(1., 5.)))
                UsdGeom.Xformable(sun.GetPrim()).GetOrderedXformOps()[0].Set(
                    Gf.Vec3f(float(rng.uniform(-60., -32.)), float(rng.uniform(8., 40.)), 0.))

    async def reset_async(self):
        """Load assets without nested Kit updates when called by python_server."""
        self._ensure_physx()
        from isaacsim.core.experimental.utils import stage as stage_utils
        await stage_utils.create_new_stage_async()
        self.stage = omni.usd.get_context().get_stage()
        root = get_assets_root_path()
        generate_tomato_plant.robot_distance_x = self.robot_distance_x
        generate_tomato_plant.output_usd_path = None
        generate_tomato_plant.create_procedural_tomato_plant(
            env_origin=Gf.Vec3d(*self.env_origin.tolist()), env_idx=self.env_idx,
            num_robots=self.num_robots, plant_sample=self.plant_sample,
            robot_usd_url=root + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda")
        self._anchor_field_plant()
        info = cumotion_harvest.setup(env_idx=self.env_idx)
        omni.timeline.get_timeline_interface().set_auto_update(False)
        self._add_wrist_camera()
        self._add_overview_camera()
        if self.field_seed is not None:
            self._add_overview_camera(opposite=True)
        self._add_field()
        for _ in range(30):
            await omni.kit.app.get_app().next_update_async()
        return info

    @staticmethod
    def _ensure_physx():
        from isaacsim.core.simulation_manager import SimulationManager
        if SimulationManager.get_active_physics_engine() != "physx":
            omni.timeline.get_timeline_interface().stop()
            if not SimulationManager.switch_physics_engine("physx"):
                raise RuntimeError("La cosecha requiere PhysX para las uniones rompibles")

    def _harvest_one(self, name, max_retries=1):
        cumotion_harvest.prepare_target(name)
        r = cumotion_harvest.approach(name)
        if r.get("unreachable"):
            print(f"[{name}] fuera de alcance ({r['dist_m']} m) -> se marca y se salta.")
            return {"tomate": name, "veredicto": "INALCANZABLE", "detalle": r}
        print(f"[{name}] {r['sector']} | standoff {r['standoff_err_mm']} mm")
        retries = 0
        while True:
            c = cumotion_harvest.catch(chunk_iters=7)
            print(f"[{name}] PID: {'|'.join(c['logs'])}")
            if c["done"]:
                break
            p = cumotion_harvest.catch_plan(max_rounds=2)
            print(f"[{name}] plan: {p}")
            if p.get("done"):
                break
            if retries >= max_retries or c.get("it", 0) >= 35:
                cumotion_harvest.abort_home()
                return {"tomate": name, "veredicto": "FALLO_CATCH",
                        "detalle": {"rmpflow": c, "plan": p}}
            retries += 1
            print(f"[{name}] reintento {retries}/{max_retries} tras pull-back...")
            cumotion_harvest.pull_back()
        f = cumotion_harvest.finish()
        ok = bool(f.get("en_cesta"))
        print(f"[{name}] agarre={f.get('agarre')} en_cesta={ok} fruto={f.get('fruta')}")
        return {"tomate": name,
                "veredicto": "OK_CESTA" if ok else ("AGARRE_SIN_CESTA" if f.get("agarre") else "FALLO_AGARRE"),
                "detalle": f}

    def harvest_all(self):
        targets = [t["name"] for t in cumotion_harvest._S["targets"]]
        self.report = []
        for name in targets:
            try:
                self.report.append(self._harvest_one(name))
            except Exception as e:
                print(f"[{name}] ERROR: {e}")
                try:
                    cumotion_harvest.abort_home()
                except Exception:
                    pass
                self.report.append({"tomate": name, "veredicto": "ERROR", "detalle": str(e)})
            for previous in self.report:
                if previous["veredicto"] == "OK_CESTA" and not cumotion_harvest.in_basket(previous["tomate"]):
                    previous["veredicto"] = "FALLO_VALIDACION_CESTA"
            with open(os.path.join(script_dir, "harvest_report.json"), "w", encoding="utf-8") as stream:
                json.dump(self.report, stream, ensure_ascii=False, indent=2)
        print("\n===== RESUMEN =====")
        for r in self.report:
            print(f"  {r['tomate']}: {r['veredicto']}")
        try:
            print("Posiciones finales:", cumotion_harvest.final_positions())
        except Exception as e:
            print(f"(sin posiciones finales: {e})")
        return self.report

    def close(self):
        if self.simulation_app is not None:
            print("[TomatoHarvestEnv] Cerrando SimulationApp...")
            self.simulation_app.close()
        else:
            print("[TomatoHarvestEnv] Ejecución en GUI completada.")


def main():
    env = TomatoHarvestEnv(field_seed=27 if "--field" in sys.argv else None)
    env.reset()
    # Physics is stepped explicitly; Kit updates here only draw the new state.
    omni.timeline.get_timeline_interface().set_auto_update(False)
    cumotion_harvest._S["render_updates"] = False
    print("Escena lista; cosecha automática desactivada. Brazo en pose inicial.")
    if simulation_app is not None:
        while simulation_app.is_running():
            simulation_app.update()
    env.close()


async def main_async():
    """Script Editor entry point; reuse the running Kit application."""
    env = TomatoHarvestEnv()
    await env.reset_async()
    print("Escena lista; cosecha automática desactivada. Brazo en pose inicial.")


if __name__ == "__main__":
    if simulation_app is None:
        import asyncio
        asyncio.ensure_future(main_async())
    else:
        main()
