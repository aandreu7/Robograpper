"""Send with Isaac Sim's isaacsim_send.py --file validate_harvest.py.

Optional injected arguments: project_dir, targets, field_seed, report_filename,
continue_after_drop.
The server supports top-level await. No pose attachments or object teleports.
"""
import sys
import os
import json
import time
from pathlib import Path

try:
    project_dir
except NameError:
    project_dir = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, str(Path(project_dir) / "simulation"))
import harvest_env

# Kit's fast importer can cache bytecode across repeated server calls.
if "prepared_scene" in globals():
    env, setup = prepared_scene
else:
    for module in (harvest_env,):
        with open(module.__file__, encoding="utf-8") as source:
            exec(compile(source.read(), module.__file__, "exec"), module.__dict__)
    for module in (harvest_env.generate_tomato_plant, harvest_env.cumotion_harvest):
        with open(module.__file__, encoding="utf-8") as source:
            exec(compile(source.read(), module.__file__, "exec"), module.__dict__)
    env = harvest_env.TomatoHarvestEnv(field_seed=globals().get("field_seed"))
    setup = await env.reset_async()
h = harvest_env.cumotion_harvest
try:
    names = targets
except NameError:
    names = [entry["name"] for entry in setup["targets"]]
globals().pop("targets", None)
report = {"setup": setup, "results": [], "complete": False}
initial_positions = {entry["name"]: h._fruit_live(entry["name"])[0].copy() for entry in setup["targets"]}
report_path = os.path.join(project_dir, globals().get("report_filename", "validation_report.json"))
with open(report_path, "w", encoding="utf-8") as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
started = time.monotonic()
for name in names:
    try:
        result = env._harvest_one(name)
    except Exception as error:
        result = {"tomate": name, "veredicto": "ERROR", "detalle": str(error)}
        if globals().get("continue_after_drop") and str(error) == "TRANSPORT: fruto perdido antes de soltar":
            try:
                h.abort_home()
            except Exception as recovery_error:
                result["recovery_error"] = str(recovery_error)
                report["results"].append(result)
                break
        else:
            # Preserve the diagnostic scene when the gripper may still hold fruit.
            report["results"].append(result)
            break
    report["results"].append(result)
    attempted = {r["tomate"] for r in report["results"]}
    displacements = {n: float(__import__("numpy").linalg.norm(h._fruit_live(n)[0]-p))
                     for n,p in initial_positions.items() if n not in attempted}
    result["other_fruit_displacement_m"] = displacements
    if max(displacements.values(), default=0.) > 0.03:
        result["danos_otros_frutos"] = True
        if result["veredicto"] == "OK_CESTA":
            result["veredicto"] = "DANOS_OTROS_FRUTOS"
    for old in report["results"]:
        if old["veredicto"] == "OK_CESTA" and not h.in_basket(old["tomate"]):
            old["veredicto"] = "FALLO_VALIDACION_CESTA"
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    await __import__("omni.kit.app", fromlist=["get_app"]).get_app().next_update_async()
report["complete"] = len(report["results"]) == len(names)
report["passed"] = report["complete"] and all(r["veredicto"] == "OK_CESTA" for r in report["results"])
report["elapsed_seconds"] = time.monotonic()-started
with open(report_path, "w", encoding="utf-8") as stream:
    json.dump(report, stream, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False))
