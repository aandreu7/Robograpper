"""Run the complete harvest validation on the outdoor row, without a GUI."""

import ast
import asyncio
from pathlib import Path
import sys
import traceback

from isaacsim import SimulationApp


if __name__ == "__main__":
    app = SimulationApp({
        "headless": True,
        "renderer": "RayTracedLighting",
        "extra_args": [
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
        ],
    })
    try:
        import omni.timeline
        project = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(project / "simulation"))
        from harvest_env import TomatoHarvestEnv

        env = TomatoHarvestEnv(field_seed=27)
        setup = env.reset()
        omni.timeline.get_timeline_interface().set_auto_update(False)
        validation = Path(__file__).resolve().parent / "validate_harvest.py"
        code = compile(validation.read_text(encoding="utf-8"), str(validation), "exec",
                       flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        scope = {
            "project_dir": str(project),
            "prepared_scene": (env, setup),
            "report_filename": "validation_field_report.json",
            "continue_after_drop": True,
        }
        task = asyncio.ensure_future(eval(code, scope))
        while app.is_running() and not task.done():
            app.update()
        task.result()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
