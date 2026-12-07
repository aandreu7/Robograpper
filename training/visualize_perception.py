"""Render the intermediate stages of the RGB-D fruit detector for one scene.

Uses the same functions as inference (harvest_centers.py), so every panel shows
what the detector actually computes. Writes one image per stage and a grid.

    python training/visualize_perception.py --scene examples/scenes/seed_10027 \
        --model models/harvest_centers --output examples/perception
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from harvest_centers import (HUE_BANDS, blob_peaks, fuse, hue_masks, inventory,
                             load_models, proposals)

BAND_BGR = ((40, 40, 230), (0, 200, 255), (60, 200, 60))
WHITE, GREEN, RED = (255, 255, 255), (80, 230, 80), (60, 60, 240)


def project(points, k, pose):
    """World points -> pixel coordinates in this camera."""
    if not len(points):
        return np.zeros((0, 2))
    cam = (np.asarray(points) - pose[:3, 3]) @ pose[:3, :3]
    return np.c_[k[0, 0]*cam[:, 0]/cam[:, 2] + k[0, 2] - .5, k[1, 1]*cam[:, 1]/cam[:, 2] + k[1, 2] - .5]


def label(image, text):
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(out, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .58, WHITE, 1, cv2.LINE_AA)
    return out


def panels(scene, view, models):
    folder = scene / view
    meta = json.loads((folder / "labels.json").read_text())
    k, pose = np.array(meta["camera_intrinsics"]), np.array(meta["world_from_camera"])
    bgr = cv2.imread(str(folder / "rgb.png"))
    with np.load(folder / "geometry.npz") as geom:
        depth = geom["depth_m"]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    masks = hue_masks(hsv, depth)
    dim = (bgr * .25).astype(np.uint8)

    # 1. Input colour and depth.
    valid = (depth > 0) & (depth < 4)
    near, far = np.percentile(depth[valid], (1, 99))
    depth_img = cv2.applyColorMap(np.uint8(255*np.clip((depth-near)/(far-near), 0, 1)), cv2.COLORMAP_VIRIDIS)
    depth_img[~valid] = 0

    # 2. Hue bands: one colour per band over the darkened image.
    bands = dim.copy()
    for mask, colour in zip(masks, BAND_BGR):
        bands[mask > 0] = colour

    # 3. Distance transform, per band, merged for display.
    distances, peaks = zip(*(blob_peaks(m) for m in masks))
    merged = np.max(distances, axis=0)
    dist_img = cv2.applyColorMap(np.uint8(255*np.clip(merged/max(merged.max(), 1), 0, 1)), cv2.COLORMAP_INFERNO)
    dist_img[merged == 0] = 0

    # 4. Blobs: local maxima with their inscribed circle.
    blobs = dim.copy()
    for mask, colour in zip(masks, BAND_BGR):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blobs, contours, -1, colour, 1)
    for band_peaks, distance in zip(peaks, distances):
        for u, v in band_peaks:
            r = float(distance[round(v), round(u)])
            cv2.circle(blobs, (round(u), round(v)), max(2, round(r)), WHITE, 1, cv2.LINE_AA)
            cv2.circle(blobs, (round(u), round(v)), 2, WHITE, -1)

    # 5. Forest score per proposal.
    x, _, _ = proposals(folder)
    scored = bgr.copy()
    scores = models[0].predict(x)[1].ravel() if len(x) else np.zeros(0)
    for f, s in sorted(zip(x, scores), key=lambda item: item[1]):  # accepted drawn on top
        u, v = round(f[2]*k[0, 0] + k[0, 2] - .5), round(f[3]*k[1, 1] + k[1, 2] - .5)
        if s >= .5:
            cv2.circle(scored, (u, v), max(5, round(f[1])), GREEN, 2, cv2.LINE_AA)
        else:
            cv2.circle(scored, (u, v), max(3, round(f[1])), RED, 1, cv2.LINE_AA)
    kept = int((scores >= .5).sum())

    # 6. Two-view fused centres (after offset regression) against ground truth.
    detections = fuse(((side, proposals(scene / side)) for side in ("right", "left")), models)
    truth = [t["center_world_m"] for t in inventory(scene)]
    final = bgr.copy()
    for u, v in project(truth, k, pose):
        cv2.circle(final, (round(u), round(v)), 9, WHITE, 1, cv2.LINE_AA)
    for (u, v), d in zip(project([d["world_m"] for d in detections], k, pose), detections):
        cv2.drawMarker(final, (round(u), round(v)), GREEN if len(d["views"]) == 2 else (0, 200, 255),
                       cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)

    return [
        ("1_rgb", "1. RGB input", bgr),
        ("2_depth", "2. Metric depth", depth_img),
        ("3_hue_bands", "3. Hue bands: red / orange-yellow / green", bands),
        ("4_distance", "4. Distance transform", dist_img),
        ("5_blobs", f"5. Blobs: {len(x)} peaks + inscribed circles", blobs),
        ("6_scored", f"6. Forest score: {kept} kept (green), {len(x)-kept} rejected", scored),
        ("7_fused", f"7. Fused 3D centres (+) vs ground truth (ring): {len(detections)}/{len(truth)}", final),
    ], len(detections), len(truth)


def main(args):
    models = load_models(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    stages, found, total = panels(args.scene, args.view, models)
    for stem, title, image in stages:
        cv2.imwrite(str(args.output / f"{stem}.jpg"), label(image, title), [cv2.IMWRITE_JPEG_QUALITY, 90])
    tiles = [label(image, title) for _, title, image in stages]
    legend = np.full_like(tiles[0], 24)
    for i, line in enumerate((f"Scene {args.scene.name}, {args.view} camera",
                              "", "3: red = red band, yellow = orange/yellow,",
                              "   green = green band",
                              "5: white circles = inscribed circle per peak",
                              "6: forest score >= 0.5 kept",
                              "7: + green = seen by both cameras,",
                              "   + yellow = one camera; white ring = ground truth")):
        cv2.putText(legend, line, (16, 50 + 34*i), cv2.FONT_HERSHEY_SIMPLEX, .55, WHITE, 1, cv2.LINE_AA)
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:] + [legend])])
    cv2.imwrite(str(args.output / "pipeline.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{args.scene.name}/{args.view}: {found} fused detections, {total} labelled fruit -> {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/harvest_centers"))
    parser.add_argument("--view", choices=("right", "left"), default="right")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
