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
        result = {"tomato": name, "outcome": "ERROR", "detail": str(error)}
    report["results"] = [r for r in report["results"] if r["tomato"] != name]+[result]
    for previous in report["results"]:
        if previous["outcome"] == "IN_BASKET" and not h.in_basket(previous["tomato"]):
            previous["outcome"] = "BASKET_VALIDATION_FAILED"
    report["complete"] = len(report["results"]) == len(report["setup"]["targets"])
    report["passed"] = report["complete"] and all(r["outcome"] == "IN_BASKET" for r in report["results"])
    report["resumed_after_approach_failure"] = True
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(result)
    if result["outcome"] != "IN_BASKET":
        break
    await __import__("omni.kit.app", fromlist=["get_app"]).get_app().next_update_async()
