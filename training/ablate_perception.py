"""Offline ablations of the RGB-D fruit detector on held-out scenes.

Each variant removes one component of training/harvest_centers.py. The full variant
is checked against the production predict() so the comparison uses the real code.

    python training/ablate_perception.py --data data/datasets/<held-out set> \
        --model models/harvest_centers --scenes 100 --output ablation.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from harvest_centers import inventory, load_models, predict, proposals

VARIANTS = {
    "full": {},
    "right camera only": dict(views=("right",)),
    "left camera only": dict(views=("left",)),
    "no proposal scoring (accept every blob)": dict(score=False),
    "no centre-offset regression": dict(offsets=False),
    "surface point (no radius push, no regression)": dict(offsets=False, push=False),
    "no clustering (no fusion, no duplicate suppression)": dict(fuse=False),
}


def detect(folder, models, views=("right", "left"), score=True, offsets=True, push=True, fuse=True):
    candidates = []
    for view in views:
        x, pts, pose = proposals(folder/view)
        if not len(x):
            continue
        scores, *offset = [m.predict(x)[1].ravel() for m in models]
        if not push:
            # proposals() places the point one metric radius behind the surface; undo it.
            rays = pts/np.linalg.norm(pts, axis=1, keepdims=True)
            pts = pts - rays*(x[:, 9]*np.linalg.norm(pts, axis=1)/pts[:, 2])[:, None]
        if offsets:
            pts = pts + np.stack(offset, axis=1)/1000
        world = pts @ pose[:3, :3].T + pose[:3, 3]
        keep = scores >= .5 if score else np.ones(len(scores), bool)
        candidates.extend((s if score else 1., p, view) for s, p, k in zip(scores, world, keep) if k)
    clusters = []
    for s, p, view in sorted(candidates, key=lambda a: -a[0]):
        distances = [np.linalg.norm(p-c["world_m"]) for c in clusters] if fuse else []
        if not distances or min(distances) > .026:
            clusters.append(dict(world_m=p, score=float(s), views=[view]))
        else:
            c = clusters[int(np.argmin(distances))]
            if view not in c["views"]:
                c["world_m"] = (c["world_m"]*c["score"]+p*s)/(c["score"]+s)
                c["views"].append(view)
    return [c["world_m"] for c in clusters]


def match(pred, gt):
    if not len(pred) or not len(gt):
        return 0, np.zeros(0)
    d = cdist(pred, gt)
    i, j = linear_sum_assignment(np.where(d <= .020, d, 1000.))
    good = d[i, j] <= .020
    return int(good.sum()), d[i, j][good]*1000


def main(args):
    models = load_models(args.model)
    folders = sorted(p.parent for p in args.data.glob("sample_*/sample.json"))[:args.scenes]
    # The full variant must reproduce the production detector exactly.
    for folder in folders[:5]:
        reference = np.array([d["world_m"] for d in predict(folder, models)])
        assert np.allclose(np.array(detect(folder, models)), reference), folder
    rows = {}
    for name, flags in VARIANTS.items():
        hits = predicted = targets = 0
        errors = []
        for folder in folders:
            gt = [t["center_world_m"] for t in inventory(folder)]
            pred = detect(folder, models, **flags)
            h, e = match(pred, gt)
            hits, predicted, targets = hits+h, predicted+len(pred), targets+len(gt)
            errors.extend(e)
        rows[name] = dict(hits=hits, predicted=predicted, targets=targets,
                          recall=hits/targets, precision=hits/max(predicted, 1),
                          false_positives_per_scene=(predicted-hits)/len(folders),
                          median_mm=float(np.median(errors)), p95_mm=float(np.percentile(errors, 95)))
        print(f"{name:48s} recall {rows[name]['recall']:.3f}  precision {rows[name]['precision']:.3f}  "
              f"median {rows[name]['median_mm']:.2f} mm  p95 {rows[name]['p95_mm']:.2f} mm", flush=True)
    args.output.write_text(json.dumps(dict(dataset=args.data.name, scenes=len(folders), variants=rows), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/harvest_centers"))
    parser.add_argument("--scenes", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
