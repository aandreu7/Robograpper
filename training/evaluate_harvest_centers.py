"""Evaluate a frozen detector on a separate seed range, or infer one scene."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from harvest_centers import counts, inventory, load_models, predict, summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", type=Path)
    source.add_argument("--data", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    models = load_models(args.model)
    if args.scene:
        print(json.dumps(predict(args.scene, models), indent=2))
    else:
        rows = json.loads((args.data/"manifest.json").read_text())[:args.limit]
        result = dict(dataset=args.data.name, scenes=len(rows), first_seed=rows[0]["scene_seed"],
                      last_seed=rows[-1]["scene_seed"])
        for views in (("right",), ("right", "left")):
            stats, errors = [], []
            for row in rows:
                scene = args.data/row["folder"]
                gt = [t["center_world_m"] for t in inventory(scene)]
                pts = [d["world_m"] for d in predict(scene, models, views)]
                stats.append(counts(pts, gt))
                if pts and gt:
                    distances = cdist(pts, gt)
                    i, j = linear_sum_assignment(distances)
                    errors.extend(1000*distances[i, j])
            result["+".join(views)] = dict(**summarize(stats), matched_pairs=len(errors),
                                           median_mm=float(np.median(errors)),
                                           p95_mm=float(np.percentile(errors, 95)))
        print(json.dumps(result, indent=2))
