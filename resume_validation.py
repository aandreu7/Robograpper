"""Resume failed/unattempted targets in the existing full_validation context.

Run only after a failed approach with no fruit held. Keeps the existing scene.
Injected targets lists the remaining fruits. Replaces the approach function only,
so controller state and the already harvested prefix remain available.
"""
import ast
tree = ast.parse(open(h.__file__, encoding="utf-8").read())
definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ("approach", "finish")]
exec(compile(ast.Module(body=definitions, type_ignores=[]), h.__file__, "exec"), h.__dict__)
for name in targets:
    try:
        result = env._harvest_one(name)
    except Exception as error:
        result = {"tomate": name, "veredicto": "ERROR", "detalle": str(error)}
    report["results"] = [r for r in report["results"] if r["tomate"] != name]+[result]
    for previous in report["results"]:
        if previous["veredicto"] == "OK_CESTA" and not h.in_basket(previous["tomate"]):
            previous["veredicto"] = "FALLO_VALIDACION_CESTA"
    report["complete"] = len(report["results"]) == len(report["setup"]["targets"])
    report["passed"] = report["complete"] and all(r["veredicto"] == "OK_CESTA" for r in report["results"])
    report["resumed_after_approach_failure"] = True
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(result)
    if result["veredicto"] != "OK_CESTA":
        break
    await __import__("omni.kit.app", fromlist=["get_app"]).get_app().next_update_async()
