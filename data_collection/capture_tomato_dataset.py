"""Capture synchronized RGB-D pairs and tomato labels from Isaac Sim."""

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from time import perf_counter
import traceback

from isaacsim import SimulationApp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "simulation"))


NUM_QUERIES = 15
RESOLUTION = (480, 360)
FRAME_MARGIN_PX = 14
PREFERRED_FOCAL_LENGTH = 48.0
VIEWS = (("right", "FixedOverviewRGBD"), ("left", "FixedOppositeRGBD"))


def write_json_atomic(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def frame_plant(stage, camera, plant_path):
    """Keep the camera position and fit the entire plant within the image."""
    from itertools import product
    import numpy as np
    from pxr import Gf, Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    root = stage.GetPrimAtPath(plant_path)
    plant_points = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        else:
            bbox = bounds.ComputeUntransformedBound(prim).GetRange()
            if bbox.IsEmpty():
                continue
            points = np.array(list(product(*zip(bbox.GetMin(), bbox.GetMax()))), dtype=float)
        transform = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        plant_points.append(points @ transform[:3, :3].T + transform[:3, 3])
    world_points = np.concatenate(plant_points)
    pose = cache.GetLocalToWorldTransform(camera.GetPrim())
    eye = pose.ExtractTranslation()

    def project_rays(pose):
        matrix = np.diag([1., -1., -1., 1.]) @ np.asarray(pose.GetInverse()).T
        points = world_points @ matrix[:3, :3].T + matrix[:3, 3]
        if np.any(points[:, 2] <= 0):
            raise RuntimeError("The plant intersects the camera plane.")
        return points[:, :2] / points[:, 2:]

    for _ in range(3):
        rays = project_rays(pose)
        x, y = ((rays.max(0) + rays.min(0)) / 2).tolist()
        direction = pose.TransformDir(Gf.Vec3d(x, -y, -1.))
        pose = Gf.Matrix4d().SetLookAt(eye, eye + direction, Gf.Vec3d(0, 0, 1)).GetInverse()
    UsdGeom.Xformable(camera.GetPrim()).GetOrderedXformOps()[0].Set(pose)
    width, height = RESOLUTION
    center = np.array((width / 2, height / 2))
    aperture = (camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get())
    projection_per_focal = project_rays(pose) * np.array(RESOLUTION) / aperture
    max_focal = np.min((center - FRAME_MARGIN_PX) / np.max(np.abs(projection_per_focal), axis=0))
    focal = min(PREFERRED_FOCAL_LENGTH, float(max_focal))
    camera.GetFocalLengthAttr().Set(focal)
    projected = center + projection_per_focal * camera.GetFocalLengthAttr().Get()
    return [*projected.min(0).tolist(), *projected.max(0).tolist()]


def capture(seed, output, fruit_count, slot, benchmark=False):
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import UsdGeom

    from harvest_env import TomatoHarvestEnv
    import ground_truth

    width, height = RESOLUTION
    start = perf_counter()
    row, column = slot
    origin = (1.24 * row, .58 * column, 0.)
    env = TomatoHarvestEnv(env_origin=origin, field_seed=seed, field_slot=slot,
                           plant_sample=(seed, fruit_count))
    env.reset()
    setup = {"targets": [{"name": name} for name in ground_truth.fruit_names(env.env_idx)]}
    setup_seconds = perf_counter() - start
    omni.timeline.get_timeline_interface().set_auto_update(False)
    stage = omni.usd.get_context().get_stage()
    rep.orchestrator.set_capture_on_play(False)
    views = {}
    plant_extents = {}
    try:
        for name, prim in VIEWS:
            camera = UsdGeom.Camera.Get(stage, f"/World/Env_{env.env_idx}/{prim}")
            plant_extents[name] = frame_plant(stage, camera, f"/World/Env_{env.env_idx}/Pot/Plant")
            camera.GetPrim().GetAttribute("omni:sensor:tickRate").Set(0.0)
            product = rep.create.render_product(str(camera.GetPath()), RESOLUTION, force_new=True, name=name)
            annotators = {
                name: rep.AnnotatorRegistry.get_annotator(name)
                for name in ("rgb", "distance_to_image_plane", "instance_id_segmentation")
            }
            views[name] = camera, product, annotators
            for annotator in annotators.values():
                annotator.attach(product)

        def read(annotators):
            rgb = np.asarray(annotators["rgb"].get_data())[..., :3]
            depth = np.asarray(annotators["distance_to_image_plane"].get_data()).squeeze()
            instances = annotators["instance_id_segmentation"].get_data()
            ids = np.asarray(instances["data"]).squeeze() if isinstance(instances, dict) else np.array([])
            if (rgb.shape == (height, width, 3) and depth.shape == ids.shape == (height, width)
                    and rgb.std() > 2 and np.isfinite(depth).any()
                    and instances["info"].get("idToLabels")):
                return rgb.copy(), depth.copy(), ids.copy(), instances["info"]["idToLabels"].copy()
            return None

        for _ in range(6):
            rep.orchestrator.step(rt_subframes=12, delta_time=0., pause_timeline=False)
            frames = {name: read(view[2]) for name, view in views.items()}
            if all(frame is not None for frame in frames.values()):
                break
        else:
            raise RuntimeError("The synchronized RGB, depth and instance ID buffers did not warm up.")

        elapsed = {}
        for subframes in ((1, 12) if benchmark else ()):
            start = perf_counter()
            for _ in range(12):
                rep.orchestrator.step(rt_subframes=subframes, delta_time=0., pause_timeline=False)
                for _, _, annotators in views.values():
                    if read(annotators) is None:
                        raise RuntimeError("Missing frame during throughput measurement.")
            elapsed[str(subframes)] = (perf_counter() - start) / 12

        start = perf_counter()
        visible = {}
        for name, (camera, _, _) in views.items():
            visible[name] = write_view(env, setup, stage, camera, frames[name], seed, output / name,
                                       plant_extents[name])
        inventory = []
        for entry in setup["targets"]:
            name = entry["name"]
            path = f"/World/Env_{env.env_idx}/Pot/Plant/Tomatoes/{name}/Fruit"
            mesh = UsdGeom.Mesh.Get(stage, path)
            diameters = np.ptp(np.asarray(mesh.GetPointsAttr().Get()), axis=0)
            inventory.append({
                "id": path,
                "color": mesh.GetPrim().GetAttribute("dataset:color").Get(),
                "center_world_m": ground_truth.fruit_center(name, env.env_idx).tolist(),
                "diameters_local_m": diameters.tolist(),
                "diameter_equivalent_m": float(np.cbrt(np.prod(diameters))),
                "visible_in": [view for view in visible if path in visible[view]],
            })
        if len(inventory) != fruit_count:
            raise RuntimeError(f"Incorrect fruit count for seed {seed}")
        stats = {
            "query_count": NUM_QUERIES,
            "scene_setup_seconds": setup_seconds,
            "seconds_per_pair_render_and_read": elapsed,
            "seconds_to_label_and_write_pair_including_preview": perf_counter() - start,
            "training_bytes_per_pair": sum(
                (output / view / filename).stat().st_size for view in views
                for filename in ("rgb.png", "geometry.npz", "labels.json")
            ),
        }
        (output / "benchmark.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        sample = {
            "scene_seed": seed, "query_count": NUM_QUERIES, "field_slot": list(slot), "setup_origin_world_m": list(origin),
            "fruit_count": len(inventory), "visible_counts": {view: len(paths) for view, paths in visible.items()},
            "tomatoes": inventory,
            "training_bytes": stats["training_bytes_per_pair"],
        }
        sample["stored_bytes"] = sum(file.stat().st_size for file in output.rglob("*")
                                     if file.is_file() and file.name not in ("sample.json", "sample.tmp"))
        write_json_atomic(output / "sample.json", sample)
        return sample
    finally:
        for _, product, annotators in views.values():
            for annotator in annotators.values():
                annotator.detach()
            product.destroy()


def write_view(env, setup, stage, camera, frame, seed, output, plant_extent):
    import numpy as np
    from PIL import Image, ImageDraw
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull
    import ground_truth

    width, height = RESOLUTION
    rgb, depth, ids, id_paths = frame
    focal = camera.GetFocalLengthAttr().Get()
    fx = width * focal / camera.GetHorizontalApertureAttr().Get()
    fy = height * focal / camera.GetVerticalApertureAttr().Get()
    cx, cy = width / 2, height / 2
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    # USD matrices multiply row vectors. Convert to the column-vector
    # convention and flip the USD camera's up and back axes.
    world_from_usd_camera = np.asarray(cache.GetLocalToWorldTransform(camera.GetPrim())).T
    world_from_camera = world_from_usd_camera @ np.diag([1., -1., -1., 1.])
    camera_from_world = np.linalg.inv(world_from_camera)

    def transform(points, matrix):
        return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]

    def project(points):
        return points[..., :2] / points[..., 2:3] * (fx, fy) + (cx, cy)

    def silhouette(points):
        hull = points[ConvexHull(points).vertices]
        # Use a small local canvas so the denominator includes pixels outside
        # the image if a fruit straddles its edge.
        origin = np.floor(hull.min(axis=0)).astype(int)
        span = np.ceil(hull.max(axis=0)).astype(int) - origin + 2
        image = Image.new("1", tuple(span.tolist()))
        ImageDraw.Draw(image).polygon([tuple(p) for p in (hull - origin - .5)], fill=1)
        return int(np.asarray(image).sum())

    valid = np.isfinite(depth) & (depth > 0)
    active = {
        f"/World/Env_{env.env_idx}/Pot/Plant/Tomatoes/{entry['name']}/Fruit": entry["name"]
        for entry in setup["targets"]
    }
    labels = []
    tomato_ids = np.zeros((height, width), dtype=np.int32)
    for instance_id, path in id_paths.items():
        if not isinstance(path, str) or path not in active:
            continue
        instance_id = int(instance_id)
        mask = ids == instance_id
        visible = int(mask.sum())
        if not visible:
            continue
        fruit = UsdGeom.Mesh.Get(stage, path)
        vertices = np.asarray(fruit.GetPointsAttr().Get(), dtype=float)
        dimensions = np.ptp(vertices, axis=0)
        world_from_mesh = np.asarray(cache.GetLocalToWorldTransform(fruit.GetPrim())).T
        points = transform(vertices, camera_from_world @ world_from_mesh)
        center_world = ground_truth.fruit_center(active[path], env.env_idx)
        center = transform(center_world, camera_from_world)
        uv = project(center)
        if points[:, 2].min() <= 0:
            raise RuntimeError(f"Tomato intersects the camera plane: {path}")
        projected = project(points)
        yy, xx = np.nonzero(mask)
        margin = 2.5
        if np.any(np.array((xx.min(), yy.min())) + .5 < projected.min(0) - margin) or np.any(
                np.array((xx.max(), yy.max())) + .5 > projected.max(0) + margin):
            raise RuntimeError(f"Instance pixels disagree with projected geometry: {path}")
        observed_z = depth[mask & valid]
        if observed_z.size and not points[:, 2].min() - .01 <= np.median(observed_z) <= points[:, 2].max() + .01:
            raise RuntimeError(f"Instance depth disagrees with metric geometry: {path}")
        labels.append({
            "id": path, "instance_id": instance_id, "harvest_target": True,
            "color": fruit.GetPrim().GetAttribute("dataset:color").Get(),
            "center_camera_m": center.tolist(), "diameters_local_m": dimensions.tolist(),
            "diameter_equivalent_m": float(np.cbrt(np.prod(dimensions))),
            "center_uv_px": uv.tolist(), "visible_pixels": visible,
            "visible_fraction_estimate": min(1., visible / max(1, silhouette(projected))),
        })
        tomato_ids[mask] = instance_id
    labels.sort(key=lambda fruit: (fruit["center_uv_px"][0], fruit["id"]))
    if len(labels) > NUM_QUERIES:
        raise RuntimeError("More harvest targets than model queries.")

    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(output / "rgb.png")
    np.savez_compressed(output / "geometry.npz", depth_m=depth.astype(np.float32),
                        depth_valid=valid, tomato_instance_id=tomato_ids)
    metadata = {
        "scene_seed": seed, "image_size_wh": [width, height],
        "camera_path": str(camera.GetPath()), "query_count": NUM_QUERIES,
        "focal_length_usd": focal, "plant_bounds_uv_px": plant_extent,
        "camera_coordinates": "X right, Y down, Z forward; meters",
        "camera_intrinsics": [[fx, 0., cx], [0., fy, cy], [0., 0., 1.]],
        "pixel_coordinates": "image top-left corner at (0,0); first pixel center at (0.5,0.5)",
        "world_from_camera": world_from_camera.tolist(),
        "depth_definition": "distance along the optical axis in meters",
        "visible_fraction_method": "visible instance pixels / projected unoccluded convex silhouette, approx.",
        "tomatoes": labels,
    }
    (output / "labels.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    preview = Image.fromarray(rgb).resize((width * 2, height * 2))
    draw = ImageDraw.Draw(preview)
    for i, fruit in enumerate(labels, 1):
        x, y = (v * 2 for v in fruit["center_uv_px"])
        color = "#35faff"
        draw.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
        draw.text((x+6, y-7), str(i), fill=color, stroke_width=1, stroke_fill="black")
    preview.save(output / "gt_overlay.png")
    print(f"DATASET {output}: {len(labels)} visible tomatoes, "
          f"{sum(f['harvest_target'] for f in labels)} harvest targets", flush=True)
    return {fruit["id"] for fruit in labels}


def capture_batch(args):
    rng = random.Random(args.seed)
    counts = list(range(6, 16))
    counts.extend(rng.randint(6, 15) for _ in range(max(0, args.samples - len(counts))))
    rng.shuffle(counts)
    grid = [(row, column) for row in range(3) for column in range(1, 9)]
    slots = []
    while len(slots) < args.samples:
        slots.extend(rng.sample(grid, len(grid)))
    # Preserve the original per-sample layout for data already captured. For
    # the remaining samples, keep the plant at one field slot for a block,
    # reducing scene rebuilds while retaining location diversity between blocks.
    preserved = min(args.preserve_slots, args.samples)
    block_size = max(1, args.position_block_size)
    for start in range(preserved, args.samples, block_size):
        slot = rng.choice(grid)
        slots[start:min(start + block_size, args.samples)] = [slot] * min(block_size, args.samples - start)
    args.output.mkdir(parents=True, exist_ok=True)
    samples = []
    captured = 0
    max_pair_bytes = 3_500_000
    digits = max(3, len(str(args.samples)))
    for index, (count, slot) in enumerate(zip(counts[:args.samples], slots), 1):
        folder = args.output / f"sample_{index:0{digits}d}"
        seed = args.seed + index - 1
        marker = folder / "sample.json"
        if args.resume and marker.is_file():
            sample = json.loads(marker.read_text(encoding="utf-8"))
            if (sample["scene_seed"], sample["fruit_count"]) != (seed, count):
                raise RuntimeError(f"Existing sample does not match batch specification: {folder}")
            # Earlier captures may have used a different order of field slots.
            # Keep their recorded locations when resuming the same seed/count sequence.
            if tuple(sample["field_slot"]) not in grid:
                raise RuntimeError(f"Existing sample uses an unknown field slot: {folder}")
            if set(sample["visible_counts"]) != {name for name, _ in VIEWS}:
                raise RuntimeError(f"Existing sample uses a different camera naming scheme: {folder}")
        else:
            if args.chunk_size and captured >= args.chunk_size:
                break
            free = shutil.disk_usage(args.output).free
            required = 20_000_000_000 + (args.samples - index + 1) * max_pair_bytes
            if free < required:
                raise RuntimeError(f"DISK STOP: {free / 1e9:.1f} GB free, {required / 1e9:.1f} GB required")
            print(f"CAPTURING {index}/{args.samples}: seed={seed}, fruits={count}, slot={slot}", flush=True)
            sample = capture(seed, folder, count, slot, benchmark=args.benchmark)
            captured += 1
        max_pair_bytes = max(max_pair_bytes, int(sample["stored_bytes"] * 1.2))
        samples.append({"folder": folder.name, **{k: v for k, v in sample.items() if k != "tomatoes"}})
        if captured:
            write_json_atomic(args.output / "manifest.json", samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "datasets" / "tomato_dataset_right_left")
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--chunk-size", type=int, default=0)
    parser.add_argument("--position-block-size", type=int, default=20)
    # Preserve original layouts already present in this dataset; group new ones.
    parser.add_argument("--preserve-slots", type=int, default=615)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.samples < 1 or args.chunk_size < 0:
        parser.error("--samples must be positive and --chunk-size must be nonnegative.")
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "extra_args": [
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx", "--/rtx/post/aa/op=0",
    ]})
    exit_status = 0
    try:
        capture_batch(args)
    except Exception:
        traceback.print_exc()
        exit_status = 1
    finally:
        if args.chunk_size:
            # The chunk uses synchronous writes and atomically commits its
            # manifest before exiting. Kit teardown can hang on this host.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_status)
        app.close(exit_code=exit_status)
    raise SystemExit(exit_status)
