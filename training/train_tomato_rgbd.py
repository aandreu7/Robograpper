"""Train an RGB-D camera-frame detector for the harvest plant."""

import argparse
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18


NUM_QUERIES = 15
VIEWS = ("right", "left")


class TomatoDataset(Dataset):
    """A pair is one sample; query identities follow right-camera projection."""
    def __init__(self, root, rows):
        self.samples = [root / row["folder"] for row in rows]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        folder = self.samples[index]
        rgbs, geometries, cameras, metadata = [], [], [], []
        for view in VIEWS:
            path = folder / view
            with Image.open(path / "rgb.png") as image:
                rgb = np.array(image.convert("RGB"), dtype=np.uint8)
            with np.load(path / "geometry.npz") as geo:
                depth, valid = geo["depth_m"], geo["depth_valid"]
            h, w = depth.shape
            meta = json.loads((path / "labels.json").read_text(encoding="utf-8"))
            focal = meta["camera_intrinsics"]
            cameras.append(np.array([focal[0][0] / w, focal[1][1] / h,
                                     focal[0][2] / w, focal[1][2] / h], dtype=np.float32))
            depth = np.clip(np.where(valid, depth, 0.), 0., 6.)
            depth = np.where(valid, (depth - 2.) / 2., 0.)
            rgbs.append(torch.from_numpy(rgb).permute(2, 0, 1))
            geometries.append(torch.from_numpy(np.stack((depth, valid)).astype(np.float32)))
            metadata.append(meta)

        inventory = json.loads((folder / "sample.json").read_text(encoding="utf-8"))["tomatoes"]
        right = metadata[0]
        camera_from_world = np.linalg.inv(np.asarray(right["world_from_camera"]))
        targets = []
        for item in inventory:
            # Only fruits visible in at least one view are detectable targets.
            if not item["visible_in"]:
                continue
            center = camera_from_world[:3, :3] @ item["center_world_m"] + camera_from_world[:3, 3]
            if center[2] <= 0:
                raise ValueError(f"Target behind right camera: {folder}")
            u = right["camera_intrinsics"][0][0] * center[0] / center[2] + right["camera_intrinsics"][0][2]
            targets.append((u, item["id"], center, item["diameter_equivalent_m"]))
        targets.sort(key=lambda item: (item[0], item[1]))
        if len(targets) > NUM_QUERIES:
            raise ValueError(f"More targets than queries in {folder}")
        centers = np.zeros((NUM_QUERIES, 3), dtype=np.float32)
        sizes = np.zeros(NUM_QUERIES, dtype=np.float32)
        present = np.arange(NUM_QUERIES) < len(targets)
        for i, (_, _, center, diameter) in enumerate(targets):
            centers[i], sizes[i] = center, diameter
        return (torch.stack(rgbs), torch.stack(geometries), torch.from_numpy(np.stack(cameras)),
                torch.from_numpy(centers), torch.from_numpy(sizes), torch.from_numpy(present))


class ResNetFeatures(nn.Module):
    def __init__(self, channels, pretrained_path=None):
        super().__init__()
        backbone = resnet18()
        if pretrained_path:
            backbone.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=True))
        if channels != 3:
            backbone.conv1 = nn.Conv2d(channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1)
        self.stages = nn.ModuleList([backbone.layer2, backbone.layer3, backbone.layer4])

    def forward(self, x):
        x = self.stem(x)
        outputs = []
        for stage in self.stages:
            x = stage(x)
            outputs.append(x)
        return outputs


class TomatoRGBD(nn.Module):
    """Two ResNet-18 encoders, a feature pyramid and a four-layer decoder."""

    def __init__(self, pretrained_path=None, width=128):
        super().__init__()
        self.rgb_encoder = ResNetFeatures(3, pretrained_path)
        self.depth_encoder = ResNetFeatures(2)
        self.lateral = nn.ModuleList([nn.Conv2d(2 * ch, width, 1) for ch in (128, 256, 512)])
        self.fpn = nn.ModuleList([nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width),
                                               nn.GELU()) for _ in range(2)])
        self.spatial = nn.Linear(18, width)
        self.camera = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        self.scales = nn.Parameter(torch.zeros(2, width))
        self.view_embedding = nn.Parameter(torch.zeros(2, width))
        self.queries = nn.Embedding(NUM_QUERIES, width)
        layer = nn.TransformerDecoderLayer(width, 4, width * 3, dropout=.05, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=4, norm=nn.LayerNorm(width))
        self.confidence = nn.Linear(width, 1)
        self.geometry_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 4))
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, rgb, geometry, calibration):
        batch, views = rgb.shape[:2]
        rgb = rgb.flatten(0, 1)
        geometry = geometry.flatten(0, 1)
        rgb = (rgb.float() / 255. - self.rgb_mean) / self.rgb_std
        features = [
            layer(torch.cat((a, b), dim=1))
            for layer, a, b in zip(self.lateral, self.rgb_encoder(rgb), self.depth_encoder(geometry))
        ]
        for i in (1, 0):
            features[i] = features[i] + F.interpolate(features[i + 1], features[i].shape[-2:], mode="nearest")
        memory = []
        for i, block in enumerate(self.fpn):
            x = block(features[i])
            h, w = x.shape[-2:]
            ys, xs = torch.meshgrid(torch.linspace(-1., 1., h, device=x.device),
                                    torch.linspace(-1., 1., w, device=x.device), indexing="ij")
            xy = torch.stack((xs, ys), dim=-1).reshape(-1, 2)
            phase = xy[..., None] * (math.pi * 2 ** torch.arange(4, device=x.device))
            pos = self.spatial(torch.cat((xy, phase.sin().flatten(1), phase.cos().flatten(1)), dim=-1))
            tokens = x.flatten(2).transpose(1, 2) + pos + self.scales[i]
            tokens = tokens.reshape(batch, views, -1, tokens.shape[-1])
            tokens = tokens + self.view_embedding[None, :, None, :] + self.camera(calibration)[:, :, None, :]
            memory.append(tokens.flatten(1, 2))
        query = self.queries.weight.unsqueeze(0) + self.camera(calibration[:, 0]).unsqueeze(1)
        features = self.decoder(query, torch.cat(memory, dim=1))
        raw = self.geometry_head(features).float()
        center = torch.cat((.65 * raw[..., :2].tanh(), 1. + 2. * raw[..., 2:3].sigmoid()), dim=-1)
        diameter = .015 + .065 * raw[..., 3].sigmoid()
        return self.confidence(features).squeeze(-1).float(), center, diameter


def training_loss(prediction, truth, calibration):
    confidence, centers, _ = prediction
    gt_center, _, present = truth
    weight = torch.where(present, 1., .5)
    object_loss = F.binary_cross_entropy_with_logits(confidence, present.float(), weight=weight)
    center_loss = F.smooth_l1_loss(centers[present] * 20., gt_center[present] * 20., beta=.2, reduction="sum")
    return object_loss + center_loss / present.sum().clamp_min(1)


@torch.inference_mode()
def validate(model, loader, device, amp):
    model.eval()
    errors = []
    gt_total = predictions_total = hits = 0
    loss_total = count = 0
    for batch in loader:
        rgb, dep, camera, gt, size, present = (part.to(device, non_blocking=True) for part in batch)
        with torch.autocast(device.type, enabled=amp):
            prediction = model(rgb, dep, camera)
        loss_total += float(training_loss(prediction, (gt, size, present), camera[:, 0])) * len(rgb)
        count += len(rgb)
        conf, pred, diameter = (tensor.cpu().numpy() for tensor in prediction)
        for i, mask in enumerate(batch[-1].numpy()):
            active = conf[i] >= 0.
            gt_total += int(mask.sum())
            predictions_total += int(active.sum())
            paired = active & mask
            dist = np.linalg.norm(pred[i][paired] - batch[3][i].numpy()[paired], axis=-1)
            errors.extend(dist * 1000.)
            hits += int((dist <= .020).sum())
    return {
        "loss": loss_total / count,
        "center_mean_distance_mm_same_query": float(np.mean(errors)) if errors else None,
        "center_p95_mm_same_query": float(np.percentile(errors, 95)) if errors else None,
        "recall_at_20mm": hits / max(gt_total, 1),
        "precision_at_20mm": hits / max(predictions_total, 1),
        "same_query_pairs": len(errors), "gt": gt_total, "predictions": predictions_total,
    }


def split_rows(root, output, seed, limit):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entries = [row for row in manifest if set(row["visible_counts"]) == set(VIEWS)]
    if limit:
        rng = random.Random(seed)
        entries = rng.sample(entries, min(limit, len(entries)))
    if len(entries) < 2:
        raise ValueError("Need at least two samples for training and validation.")
    random.Random(seed).shuffle(entries)
    n_val = max(1, round(len(entries) * .10))
    val, train = entries[:n_val], entries[n_val:]
    split = {"train": train, "validation": val, "validation_fraction": .10,
             "split_unit": "scene_pair", "seed": seed}
    (output / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    return train, val


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run.")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "metrics.jsonl").exists():
        raise FileExistsError("Choose a fresh output directory to avoid mixing training runs")
    rows_train, rows_val = split_rows(args.data, args.output, args.seed, args.max_scenes)
    options = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True,
               "persistent_workers": args.workers > 0}
    training = DataLoader(TomatoDataset(args.data, rows_train), shuffle=True, **options)
    validation = DataLoader(TomatoDataset(args.data, rows_val), **options)
    model = TomatoRGBD(args.rgb_weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * .05)
    scaler = torch.amp.GradScaler("cuda")
    print(f"START device={torch.cuda.get_device_name()} train_pairs={len(rows_train)} "
          f"val_pairs={len(rows_val)} batch={args.batch_size} pretrained_rgb={bool(args.rgb_weights)}", flush=True)
    best = (-1., -float("inf"))
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = perf_counter()
        running_loss = 0.
        for step, batch in enumerate(training, 1):
            rgb, dep, calibration, centers, sizes, present = (part.to(device, non_blocking=True) for part in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(rgb, dep, calibration)
            loss = training_loss(prediction, (centers, sizes, present), calibration[:, 0])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())
            if step == 1 or step % 50 == 0:
                print(f"TRAIN epoch={epoch} step={step}/{len(training)} loss={running_loss / step:.4f} "
                      f"peak_allocated_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
        metrics = validate(model, validation, device, amp=True)
        result = {"epoch": epoch, "train_loss": running_loss / len(training), "seconds": perf_counter() - start,
                  **{f"val_{key}": value for key, value in metrics.items()}}
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
        scheduler.step()
        score = (metrics["recall_at_20mm"], -metrics["loss"])
        checkpoint = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "metrics": result,
                      "query_count": NUM_QUERIES, "query_order": "right_projected_u", "input_views": VIEWS}
        temporary = args.output / "latest.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(args.output / "latest.pt")
        if score > best:
            best = score
            torch.save({"model": checkpoint["model"], "metrics": result, "query_count": NUM_QUERIES, "query_order": "right_projected_u", "input_views": VIEWS},
                       args.output / "best.tmp")
            (args.output / "best.tmp").replace(args.output / "best.pt")
        print(f"VALIDATION {json.dumps(result, allow_nan=False)}", flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/datasets/tomato_dataset_5000_right_left"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gpu-fraction", type=float, default=.5)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--rgb-weights", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.gpu_fraction <= 1:
        parser.error("epochs and batch size must be positive and gpu-fraction must be in (0, 1].")
    train(args)
