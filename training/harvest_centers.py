"""Local RGB-D proposals and metric centre refinement for the harvest plant."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def proposals(folder):
    """Inference inputs: RGB, optical depth, K and camera-to-world transform."""
    meta = json.loads((folder / "labels.json").read_text())
    k = np.array(meta["camera_intrinsics"])
    pose = np.array(meta["world_from_camera"])
    bgr = cv2.imread(str(folder / "rgb.png"))
    with np.load(folder / "geometry.npz") as geom:
        depth = geom["depth_m"]
    return image_proposals(bgr, depth, k, pose)


HUE_BANDS = ("red", "orange/yellow", "green")


def hue_masks(hsv, depth):
    """Binary masks of saturated, bright pixels in each fruit hue band (OpenCV hue 0-179)."""
    h, s, v = cv2.split(hsv)
    valid = (s > 105) & (v > 60) & (depth > 0) & (depth < 4)
    return [((hue & valid)).astype("uint8") for hue in (
        (h <= 11) | (h >= 174), (h >= 15) & (h <= 32), (h >= 33) & (h <= 49))]


def blob_peaks(mask):
    """Distance transform of a mask and its local maxima (one per round blob).

    Each mask pixel gets its Euclidean distance to the nearest background pixel,
    so a maximum is the centre of the largest inscribed circle and its value is
    that circle's radius in pixels.
    """
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    maxima = (distance >= cv2.dilate(distance, np.ones((9, 9), np.uint8))) & (distance >= 2.5)
    _, _, _, peaks = cv2.connectedComponentsWithStats(maxima.astype("uint8"))
    return distance, peaks[1:]


def image_proposals(bgr, depth, k, pose):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    features, centers = [], []
    for band, mask in enumerate(hue_masks(hsv, depth)):
        distance, peaks = blob_peaks(mask)
        for u, y in peaks:
            x, row = round(u), round(y)
            radius = float(distance[row, x])
            patch = depth[max(row-2, 0):row+3, max(x-2, 0):x+3]
            good = patch[(patch > 0) & (patch < 4)]
            if not len(good):
                continue
            z = float(np.median(good))
            ray = np.array([(u+.5-k[0, 2])/k[0, 0], (y+.5-k[1, 2])/k[1, 1], 1.])
            center = ray * (z + radius*z/k[0, 0])
            features.append([band, radius, *ray[:2], z, good.max()-good.min(),
                             *hsv[row, x], radius*z/k[0, 0], k[0, 0]])
            centers.append(center)
    return np.float32(features).reshape(-1, 11), np.array(centers).reshape(-1, 3), pose


def inventory(folder):
    return [t for t in json.loads((folder / "sample.json").read_text())["tomatoes"] if t["visible_in"]]


def train(root, rows, out):
    xs, ys, offsets = [], [], []
    for row in rows:
        folder = root / row["folder"]
        items = inventory(folder)
        for view in ("right", "left"):
            x, points, pose = proposals(folder / view)
            targets = np.array([t["center_world_m"] for t in items if view in t["visible_in"]])
            delta = np.zeros_like(points)
            if len(targets):
                targets = (targets-pose[:3, 3]) @ pose[:3, :3]
                delta = targets[cdist(points, targets).argmin(axis=1)] - points
            positive = (np.linalg.norm(delta, axis=1) < .024) & bool(len(targets))
            xs.append(x)
            ys.append(positive)
            offsets.append(delta)
    x, y, d = map(np.concatenate, (xs, ys, offsets))
    np.savez_compressed(out/"training_proposals.npz", features=x, positive=y, offset_camera_m=d)
    # Regression against a binary label yields a continuous proposal score.
    for name, inputs, outputs in [("score", x, y)] + [
        (f"offset_{i}", x[y], d[y, i]*1000) for i in range(3)
    ]:
        model = cv2.ml.RTrees_create()
        model.setMaxDepth(14)
        model.setMinSampleCount(8)
        model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 48, 0))
        model.train(inputs, cv2.ml.ROW_SAMPLE, np.float32(outputs))
        model.save(str(out/f"{name}.xml"))


def load_models(model_dir):
    names = ("score", "offset_0", "offset_1", "offset_2")
    models = []
    for name in names:
        path = model_dir / (name + ".xml")
        if not path.is_file():
            path = model_dir / (name + ".xml.gz")
        models.append(cv2.ml.RTrees_load(str(path)))
    return models


def predict(folder, models, views=("right", "left")):
    return fuse(((view, proposals(folder/view)) for view in views), models)


def fuse(view_proposals, models):
    candidates = []
    for view, (x, pts, pose) in view_proposals:
        if not len(x):
            continue
        scores, *offsets = [m.predict(x)[1].ravel() for m in models]
        world = (pts + np.stack(offsets, axis=1)/1000) @ pose[:3, :3].T + pose[:3, 3]
        candidates.extend((s, p, view) for s, p in zip(scores, world) if s >= .5)
    clusters = []
    for score, p, view in sorted(candidates, key=lambda a: -a[0]):
        distances = [np.linalg.norm(p-c["world_m"]) for c in clusters]
        if not distances or min(distances) > .026:
            clusters.append(dict(world_m=p, score=float(score), views=[view]))
        else:
            c = clusters[np.argmin(distances)]
            if view not in c["views"]:
                c["world_m"] = (c["world_m"]*c["score"]+p*score)/(c["score"]+score)
                c["views"].append(view)
    return [dict(c, world_m=c["world_m"].tolist()) for c in clusters]


def counts(pred, gt):
    if not len(pred) or not len(gt):
        return [0, len(pred), len(gt)]
    d = cdist(pred, gt)
    # Maximize the number inside the gate before minimizing their distances.
    i, j = linear_sum_assignment(np.where(d <= .020, d, 1000.))
    return [int((d[i, j] <= .020).sum()), len(pred), len(gt)]


def summarize(rows):
    tp, pred, gt = np.sum(rows, axis=0).tolist()
    return dict(hits=tp, predicted=pred, targets=gt, recall=tp/max(gt, 1), precision=tp/max(pred, 1))


def evaluate(root, rows, models):
    """Two-view detection counts over a list of scenes (20 mm gate)."""
    return summarize([counts([d["world_m"] for d in predict(root/row["folder"], models)],
                             [t["center_world_m"] for t in inventory(root/row["folder"])]) for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the proposal-score and centre-offset forests.")
    parser.add_argument("--data", type=Path, required=True, help="Dataset from capture_tomato_dataset.py")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the four forests")
    parser.add_argument("--split", type=Path, help="JSON with 'train' and 'validation' folder lists "
                        "(default: first --train scenes, then the next --validation scenes)")
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--validation", type=int, default=100)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(27)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.split:
        split = json.loads(args.split.read_text())
    else:
        folders = sorted(p.name for p in args.data.glob("sample_*") if (p/"sample.json").is_file())
        split = dict(train=folders[:args.train], validation=folders[args.train:args.train+args.validation])
    train_rows = [dict(folder=f) for f in split["train"]]
    val_rows = [dict(folder=f) for f in split["validation"]]
    (args.output/"split.json").write_text(json.dumps(split))
    train(args.data, train_rows, args.output)
    report = dict(train=len(train_rows), validation=len(val_rows),
                  detection=evaluate(args.data, val_rows, load_models(args.output)))
    (args.output/"metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
