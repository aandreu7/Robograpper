<div align="center">

![Robograpper](assets/banner.jpg)

# Robograpper

**Autonomous tomato harvesting from two RGB-D views, simulated end to end in NVIDIA Isaac Sim.**

![Isaac Sim 6.2](https://img.shields.io/badge/NVIDIA%20Isaac%20Sim-6.2-76B900?logo=nvidia&logoColor=white)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-RTrees-5C3EE8?logo=opencv&logoColor=white)
![Robot](https://img.shields.io/badge/Robot-Franka%20Panda-orange)
![Status](https://img.shields.io/badge/Validated-in%20simulation-blue)

[Problem](#1-the-problem) · [Overview](#2-what-this-repository-does) · [Technology](#3-technology) · [Methodology](#4-methodology) · [Results](#5-results) · [Reproducibility](#6-reproducibility)

</div>

![A complete simulated tomato field seen from the side. The harvesting robot and basket stand among the rows at the right.](assets/field-side.jpg)

---

## 1. The problem

Agriculture mixes tasks that are already easy to automate with tasks that **still resist it**. Navigation and coverage work, such as guiding autonomous tractors, spraying, irrigation or climate control in smart greenhouses, follow predictable geometry and tolerate centimetre-level errors. They have been optimised for years.

**Selective harvesting is different**. A picker must find a ripe fruit among leaves, stems and other fruit, judge whether it can be reached, close the hand with the right force, break the peduncle without crushing the fruit and carry it to a container. **Every plant differs**. Light changes through the day, leaves occlude the target, neighbouring fruit block the path, and a pre-grasp that is reachable on paper **may violate a joint limit** during insertion. Manual precision of this kind is why harvesting **still depends largely on human labour**.

## 2. What this repository does

Robograpper is a complete, simulated harvesting pipeline for tomato plants. A Franka Panda arm looks at the plant through **two fixed RGB-D cameras**, locates every visible fruit, chooses a reachable grasp, detaches the fruit with its fingers and drops it into a basket. It then observes again and repeats until it finds no more fruit.

The central constraint is **what the controller is allowed to know**. At run time it receives only:

- calibrated colour and depth images from the two cameras,
- the robot's own joint feedback (proprioception),
- the position of the basket.

It **never receives fruit identities, poses, instance masks or the number of fruit on the plant**. The simulator still holds ground truth, which is used to build scenes, to label *training* data and to audit the outcome *after* an episode finishes, but never to decide what the robot does.

The repository provides a reproducible environment in which perception, grasp planning and manipulation can be developed and evaluated together. It includes the procedural scene generator, a data-collection tool, trained perception models, the autonomous policy and an independent basket audit.

## 3. Technology

| Component | Role |
|---|---|
| [NVIDIA Isaac Sim 6.2](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/) (Omniverse, USD) | Scene authoring, RTX rendering of RGB and depth, PhysX rigid-body and joint simulation |
| PhysX breakable joints | Peduncles hold each fruit to the plant until the grasp exceeds a force threshold |
| Franka Panda + cuMotion | Seven-axis arm and gripper; collision-aware trajectory generation on GPU |
| Replicator | Synchronised RGB and distance-to-image-plane annotators, video capture |
| OpenCV `ml` (random forests) | Fruit proposal scoring and metric centre regression |
| NumPy, SciPy | Geometry, inverse kinematics refinement, assignment and clustering |
| FFmpeg | Recording and compositing the demonstration videos |

Tested on Ubuntu 24.04 with Python 3.12, Isaac Sim 6.2.0.0 and an RTX 2070.

## 4. Methodology

### 4.1 The virtual environment

Everything is generated procedurally, so scenes can be randomised without any manual modelling.

- **Plants** (`simulation/generate_tomato_plant.py`). Each plant has a main stem, compound leaves with bent blades and individually modelled ovoid fruit in green, yellow, orange and red ripeness states. The number of fruit (6–15), their heights and the leaf layout depend on a seed. Each fruit is a rigid body joined to the stem by a breakable PhysX joint, so detaching it requires a real pull and can fail.
- **Field** (`simulation/tomato_field.py`). The harvested plant sits inside a field of staked plants: eight rows 1.24 m apart, plants every 0.58 m, wooden stakes, twine, drip lines, undulating soil and distant hills. The interactive plant can occupy any row/column slot, so the surroundings behind each plant change.
- **Light.** Sun intensity, angle and direction are drawn from the seed, which changes shadows and highlights.
- **Robot and basket** (`simulation/harvest_env.py`, `simulation/cumotion_harvest.py`). A Franka Panda is mounted in front of the plant with a collection basket beside it. Two fixed 480×360 RGB-D cameras, `FixedOverviewRGBD` and `FixedOppositeRGBD`, look at the plant from opposite sides. Their intrinsics and poses are the calibration the perception code uses.

### 4.2 Data collection

`data_collection/capture_tomato_dataset.py` captures paired right/left RGB-D views of randomised scenes: random fruit count, field slot, plant geometry and lighting. For each scene it stores:

- `rgb.png` and metric depth (`geometry.npz`) per camera,
- camera intrinsics and the camera-to-world transform,
- ground-truth fruit centres and which views see each fruit (`sample.json`).

Capture runs in resumable chunks so a long job can be stopped and continued. The perception models shipped here were trained on 500 paired scenes. Datasets are not committed; two example scenes are in [`examples/scenes/`](examples/scenes/).

### 4.3 Perception: from pixels to fruit centres

Perception (`training/harvest_centers.py`) works per camera and then fuses the two views. The output is a 3D **centre point** per fruit in metres; it does not reconstruct the fruit's surface or volume.

![The seven stages of the perception pipeline on example scene seed_10027, right camera](examples/perception/pipeline.jpg)

*Every stage on example scene `seed_10027`, right camera. In this view, 139 candidate peaks are reduced to 13 by the forest score. After fusing both cameras, 11 of 11 fruit are found. Panels are produced by [`training/visualize_perception.py`](training/visualize_perception.py) using the inference code itself; individual stages are in [`examples/perception/`](examples/perception/).*

1. **Hue bands (panel 3).** The image is converted to HSV and split into three fruit-colour bands: red, orange/yellow and green. Only saturated, bright pixels at a valid depth below 4 m are kept. This is deliberately permissive. Sunlit soil falls into the orange/yellow band, and green leaves fall into the green band.
2. **Distance transform (panel 4).** For each band mask, every pixel is replaced by its distance to the nearest pixel outside the mask. Values are highest in the middle of compact round regions. A local maximum is the centre of the largest circle that fits inside the region, and its value is that circle's radius in pixels. Two touching tomatoes produce two maxima even when their masks merge into one region.
3. **Blobs (panel 5).** Each local maximum, at least 2.5 px deep and dominant within a 9×9 window, is one *proposal*: a candidate fruit centre in the image with an apparent radius.
4. **Initial 3D centre.** The median depth around the peak gives the distance to the visible fruit *surface*. The proposal is back-projected along its camera ray, and the point is pushed one metric radius deeper, from the surface towards the centre.
5. **Learned scoring (panel 6).** An OpenCV *random forest* regresses a binary label (is a real fruit centre within 24 mm?) from an 11-dimensional descriptor: hue band, radius, ray direction, depth, local depth range, HSV values and metric size. Its output is a continuous score, thresholded at 0.5. This step removes soil, leaves and stakes that passed the colour test.
6. **Learned refinement.** Three further forests (depth 14, 48 trees) predict the x, y, z correction in millimetres between the surface-based estimate and the true centre. The correction matters most for partly occluded fruit, whose visible radius underestimates the real one.
7. **Fusion (panel 7).** Corrected points are transformed into the world frame. Detections from the two cameras within 26 mm are merged by a score-weighted average. A fruit hidden from one camera can still be found by the other.

The forests are compact and fast, and they are versioned in [`models/harvest_centers/`](models/harvest_centers/) as `.xml.gz` files, together with the `split.json` of the 500 training and 100 validation scenes they were fitted on.

### 4.4 The autonomous policy

The policy (`simulation/visual_harvest.py`) repeats the following loop until no reachable target remains:

1. **Observe and select.** Run perception on both cameras. Rank visible fruit by number of previous attempts, then by distance to the robot.
2. **Plan an approach.** Fit a canopy axis through the observed fruit and build approximate spherical obstacles for the other fruit. Solve inverse kinematics at *both* ends of a proposed insertion, so that a pre-grasp that cannot be followed through is rejected early. cuMotion then plans a collision-free trajectory to the pre-grasp.
3. **Insert and align.** Move linearly towards the fruit while re-observing it. If the fingers occlude it, keep the last associated detection rather than switch to another fruit.
4. **Grasp and detach.** Close the gripper and reverse the recorded insertion through the same joint configurations, which breaks the peduncle.
5. **Verify and transport.** The finger aperture is the only retention check. A fruit that slipped is not carried. The robot plans to the *known* basket position, verifies the predicted pad position with forward kinematics, releases and returns.
6. **Recover.** Failed attempts are logged and the fruit is deprioritised; a fruit is attempted at most twice. A new observation starts the next attempt. A failure while retracting, transporting or returning home ends the episode, because the arm's state is then uncertain (see section 5.1).

### 4.5 Evaluation

The audit runs only **after** the policy has stopped and physics has settled for 180 steps. A fruit counts if it is inside the basket (including a margin for its radius) and moves slower than 0.05 m/s. A gripper-open command alone does not count, and the controller never sees the result. All simulator ground truth is in `simulation/ground_truth.py`. The policy (`visual_harvest.py`) and the robot primitives (`cumotion_harvest.py`) do not import it and hold no fruit state. Only the runner reads it, for the audit, the video counters and the oracle mode.

After each episode, the runner also classifies every fruit for failure analysis. It compares the fruit's initial and final positions with the attempted targets. The categories are *in basket*, *never attempted*, *attempted but still on the plant* and *detached but not in the basket*.

### 4.6 Privileged mode (perception oracle)

To separate perception errors from manipulation errors, `--mode privileged` runs **the same policy** but replaces the two cameras with an oracle. The oracle reads the exact centre of every fruit not yet in the basket from the simulator. Planning, grasping, transport and scoring are identical. Any difference between the two modes is therefore caused by perception alone.

## 5. Results

The method was evaluated end to end on **eight plants**: the four episodes of the demonstration video and four more plants (seeds 30211–31294) run without video. The plants differ in seed, fruit count (6–14), position in the field and lighting. Each plant was harvested once.

| Seed | Fruit on plant | Collected in basket | Success | Attempts |
|---:|---:|---:|---:|---:|
| 27 | 6 | 6 | 100% | 6 |
| 10149 | 8 | 7 | 87.5% | 8 |
| 11012 | 10 | 8 | 80.0% | 9 |
| 17891 | 12 | 12 | 100% | 12 |
| 30211 | 7 | 6 | 85.7% | 7 |
| 30458 | 9 | 3 | 33.3% | 5 |
| 30877 | 11 | 11 | 100% | 15 |
| 31294 | 14 | 11 | 78.6% | 15 |
| **Total** | **77** | **64** | **83.1%** | **77** |

Counts come from the independent audit described in section 4.5. The first four rows are the video episodes. Per-run results for every configuration are in [`examples/benchmark/summary.csv`](examples/benchmark/summary.csv). The full JSON reports, with every attempt and the per-fruit diagnosis, are in [`examples/benchmark/`](examples/benchmark/). Eight single episodes are still a small sample: one bad event can cost several fruit (seed 30458, below).

[![Four harvest episodes played at 4×](examples/harvest-preview.jpg)](examples/harvest-montage.mp4)

**[Watch the first four episodes at 4× (MP4)](examples/harvest-montage.mp4)**. The observer cameras are for visualisation only.

[![The two RGB-D cameras used by the policy](examples/camera-preview.jpg)](examples/camera-views.mp4)

**[Watch the two policy cameras at 1× (MP4)](examples/camera-views.mp4)**: the actual right and left RGB streams for the seed-27 episode, in real time.

### 5.1 Failure cases

Every missed fruit was traced with the per-fruit diagnosis of section 4.5, the attempt log and, for the video episodes, the recording. **No fruit was lost because perception failed to detect it.** At the start of the episodes the two-camera detector found 76 of the 77 fruit. The one it missed was detected and harvested later (figure below). All 13 losses happened during contact with the plant:

| Cause | Missed fruit | Seeds |
|---|---:|---|
| **Collision during insertion.** The measured wrist path leaves the planned straight line by more than 12 mm, the attempt is aborted and the fruit is knocked off its stem | 4 | 10149, 11012, 31294 (×2) |
| Collision during insertion; the fruit stays on the plant and is not retried before the episode ends | 1 | 30458 |
| **Retraction leaves the recorded path.** The fruit is detached but dropped on the way out | 2 | 30211, 30458 |
| **Episode ends after the retraction failure.** The policy treats it as unrecoverable and stops, leaving fruit on the plant | 3 | 30458 |
| Knocked off while the robot was handling a neighbouring fruit | 2 | 11012, 30458 |
| Slipped from the fingers during retraction; the retry collided | 1 | 31294 |

![Failed insertion in the seed-10149 episode](examples/failures/insertion_collision_10149.jpg)

*Seed 10149, fourth attempt (frames from the 1× recording). The fingers reach the fruit, but the wrist is pushed more than 12 mm off the insertion line and the policy aborts. When the arm withdraws, the fruit is gone from the stem. The audit found it outside the basket. The same fruit is lost in the same way in the oracle and no-re-observation runs (section 7.2).*

![Perception miss at the start of seed 30458](examples/failures/perception_miss_30458.jpg)

*The only fruit the two cameras miss at the start of an episode. In the right view it sits next to a detected fruit of the same colour; in the left view it is partly hidden behind the stem. The policy observes again after every harvest. It detected this fruit and put it in the basket once its neighbour had been removed.*

The worst plant, seed 30458, combines three causes. After three fruit, one insertion collided and the next retraction deviated from its path. The policy stops on any retraction failure because the arm's position is then uncertain, so four fruit were left on the plant. Treating this event as recoverable is the most direct improvement. For the three video episodes, which predate the per-fruit diagnosis, missed fruit were classified from the recording and the attempt log. The same fruit fail in the same way in the other configurations of section 7.

Collisions are not a perception problem. The oracle configuration, which knows every fruit centre exactly, has 9 insertion collisions in the same eight plants against 8 for the full method. They come from approach geometry: leaves, stems and neighbouring fruit along the 16 cm insertion line are not in the planner's obstacle model, which only contains spheres at the detected fruit and a column along the stem.

**Perception alone.** On 100 held-out scenes (seeds 10027–10126) the two-camera detector matched 1,050 of 1,051 labelled fruit within 20 mm, with a median error of 2.23 mm and one false positive. The right camera alone matched 1,006. This is measured on the same synthetic scene generator. It does not establish performance on real crops, with real sensor noise, damage to fruit or throughput.

## 6. Reproducibility

### 6.1 Repository layout

```text
Robograpper/
├── assets/            Banner and field image used by this README
├── data_collection/   RGB-D dataset capture and the showcase render
├── simulation/        Procedural plant and field, robot environment, cuMotion
│                      primitives, ground truth and the autonomous harvest policy
├── training/          Random-forest perception: training, evaluation, ablations, figures
├── validation/        Whole-episode runner, audit, failure diagnosis, video recorder
├── models/
│   └── harvest_centers/   Four trained forests (.xml.gz) and their data split
├── examples/          Videos, RGB-D scenes, perception figures, benchmark and
│                      ablation results, failure cases
└── scripts/           Benchmark, video recording, compositing and checks
```

| Path | Purpose |
|---|---|
| `simulation/visual_harvest.py` | The online harvest policy (shared by both modes) |
| `training/visualize_perception.py` | Renders the perception stages for one scene |
| `simulation/cumotion_harvest.py` | Robot kinematics, Cartesian and joint motion, gripper |
| `simulation/ground_truth.py` | Simulator fruit state, for labels, the oracle and the audit only |
| `training/harvest_centers.py` | Proposal, scoring, refinement and fusion |
| `validation/compare_picking.py` | Runs one plant in any configuration, then audits and diagnoses it |
| `training/ablate_perception.py` | Offline perception ablations |
| `scripts/run_benchmark.sh` | Eight plants × four configurations (section 7) |
| `scripts/summarize_benchmark.py` | Turns benchmark runs into the tables of sections 5 and 7 |
| `scripts/record_demo.sh` | Records the four demonstration episodes |
| `scripts/compose_demo.py` | Builds the four-panel collage with audited counters |

### 6.2 Requirements

Linux, an RTX-capable NVIDIA GPU, Python 3.12 and [Isaac Sim 6.2 installed from pip](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html). The first scene load downloads NVIDIA's Franka assets. Accepting NVIDIA's licence terms is up to the user. FFmpeg is needed only for video. Run all commands from the repository root with the Isaac Sim environment active.

### 6.3 Try perception without Isaac Sim

```bash
# Needs NumPy, SciPy and OpenCV with the ml module.
python training/evaluate_harvest_centers.py --model models/harvest_centers \
  --scene examples/scenes/seed_10027
```

This prints 11 detections. Each has `world_m` (x, y, z in metres), `score` and the contributing `views`. To render every intermediate stage of the same scene:

```bash
python training/visualize_perception.py --scene examples/scenes/seed_10027 \
  --output examples/perception
```

### 6.4 Harvest one plant

```bash
python validation/compare_picking.py --mode visual --seed 17891 --fruits 12 \
  --field-slot 1 2 --output training_runs/visual_17891.json
```

The JSON file lists each attempted target, its outcome and the final basket audit. Replace `--mode visual` with `--mode privileged` to run the same policy with the perception oracle (section 4.6). `--no-score` skips even the post-episode audit. `--fruits` accepts 6–15. `--field-slot ROW COLUMN` chooses the position in the field (row 0–2, column 1–8). The ablation switches are `--views right|left` and `--no-refine`. `--snapshot DIR` saves the two initial camera views with labels, in the format of `examples/scenes/`, and exits.

### 6.5 Collect data and retrain

```bash
python data_collection/capture_tomato_dataset.py --samples 500 --seed 27 \
  --output data/datasets/pilot --chunk-size 100 --resume
```

```bash
# Fit the four forests (default: first 500 scenes train, next 100 validate).
python training/harvest_centers.py --data data/datasets/pilot --output models/my_forests
# Or reuse an explicit split, e.g. the one shipped with the models.
python training/harvest_centers.py --data DATASET --split models/harvest_centers/split.json \
  --output models/my_forests
```

The command writes the forests, the split and validation metrics. The included forests are enough to run every other step.

### 6.6 Run the benchmark and the ablations

```bash
# Eight plants x four configurations, about 2-4 minutes per episode; resumable.
scripts/run_benchmark.sh training_runs/benchmark
python scripts/summarize_benchmark.py training_runs/benchmark examples/benchmark/summary.csv

# Offline perception ablations on a held-out dataset (no Isaac Sim needed).
python training/ablate_perception.py --data data/datasets/HELD_OUT --scenes 100 \
  --output examples/ablations/perception.json

# Initial camera views of one plant, then the perception stages on them.
python validation/compare_picking.py --mode visual --seed 30458 --fruits 9 \
  --field-slot 1 6 --snapshot training_runs/snapshots/seed_30458 --output unused.json
python training/visualize_perception.py --scene training_runs/snapshots/seed_30458 \
  --output training_runs/snapshots/seed_30458/stages
```

`run_benchmark.sh` runs the configurations `full`, `oracle`, `right_only` and `no_refine` for the eight plants of sections 5 and 7. To use the video recordings for the first four plants, as in this README, copy their JSON reports into `training_runs/benchmark/full/` before starting.

### 6.7 Regenerate the field image and videos

```bash
python data_collection/capture_showcase.py --output training_runs/showcase

# Four episodes at real-time speed, then the collage and its 4x copy.
scripts/record_demo.sh training_runs/clips
python scripts/compose_demo.py training_runs/clips training_runs/montage-1x.mp4
ffmpeg -i training_runs/montage-1x.mp4 -filter:v "setpts=0.25*PTS" -r 60 -an \
  training_runs/harvest-montage-4x.mp4
python scripts/check_demo.py training_runs/clips training_runs/harvest-montage-4x.mp4

# Seed-27 policy cameras at 1x.
python validation/compare_picking.py --mode visual --seed 27 --fruits 6 --field-slot 0 1 \
  --video training_runs/clips/camera-27.mp4 --camera-only \
  --output training_runs/clips/camera-27.json
python scripts/compose_camera_views.py training_runs/clips/camera-27 training_runs/camera-views.mp4
```

Recording takes tens of minutes per episode, because three cameras are rendered every four physics steps. Without video, an episode takes 2–4 minutes on an RTX 2070. Results may differ slightly between machines and driver versions.

## 7. Ablations

Each ablation removes one component and keeps everything else fixed. The perception ablations are measured offline on many scenes. The end-to-end ablations run the complete policy on the eight plants of section 5.

### 7.1 Perception components

The 100 held-out scenes are seeds 10027–10126, never used for training. A detection is correct if it lies within 20 mm of a labelled fruit centre (one-to-one matching). Errors are distances for correct detections.

| Variant | Recall | Precision | False positives / scene | Median error (mm) | 95th pct. (mm) |
|---|---:|---:|---:|---:|---:|
| Full | 99.9% | 99.9% | 0.01 | 2.23 | 7.0 |
| Right camera only | 95.7% | 99.8% | 0.02 | 2.10 | 7.6 |
| Left camera only | 90.7% | 99.6% | 0.04 | 3.13 | 12.4 |
| No proposal scoring (accept every blob) | 99.9% | 4.0% | 255.29 | 2.28 | 7.5 |
| No centre-offset regression | 99.0% | 83.1% | 2.11 | 6.34 | 16.2 |
| Surface point (no radius push, no regression) | 65.7% | 35.0% | 12.82 | 16.63 | 19.7 |
| No clustering (no fusion, no duplicate suppression) | 99.9% | 34.4% | 20.04 | 1.38 | 3.7 |

- **Two cameras matter for coverage.** A single camera misses 4–9% of fruit, those hidden from its side by the stem, leaves or other fruit. The left camera is the weaker of the two. In its view the robot arm stands in front of part of the plant (figure in section 5.1).
- **The proposal forest is what makes colour segmentation usable.** Without it, every orange or green blob becomes a target: about 255 false detections per scene, 24 per real fruit, mostly sunlit soil and leaves (see panel 6 of the perception figure).
- **Learned centre regression roughly triples the accuracy.** Median error grows from 2.2 to 6.3 mm without it, and 17% of detections fall outside 20 mm. Using the raw depth surface instead of a centre adds a full fruit radius of error (17 mm median).
- **Clustering is required.** Without merging, the same fruit is reported several times. Precision drops to 34%, and the policy would attempt the same fruit repeatedly. The low error of this variant is an artefact: with duplicates, matching can pick the closest copy.

**On the eight benchmark plants, at the start of each episode** ([`examples/ablations/initial_detection.json`](examples/ablations/initial_detection.json)): two cameras detect 76/77 fruit, the right camera alone 70/77 and the left camera alone 67/77.

### 7.2 End-to-end ablations

| Seed | Full method | Right camera only | No re-observation during insertion | Perception oracle |
|---:|---:|---:|---:|---:|
| 27 | 6/6 | 6/6 | 6/6 | 6/6 |
| 10149 | 7/8 | 8/8 | 7/8 | 7/8 |
| 11012 | 8/10 | 8/10 | 9/10 | 9/10 |
| 17891 | 12/12 | 11/12 | 1/12 | 12/12 |
| 30211 | 6/7 | 6/7 | 7/7 | 7/7 |
| 30458 | 3/9 | 2/9 | 7/9 | 9/9 |
| 30877 | 11/11 | 11/11 | 11/11 | 10/11 |
| 31294 | 11/14 | 12/14 | 11/14 | 12/14 |
| **Fruit in basket** | **64/77 (83.1%)** | **64/77 (83.1%)** | **59/77 (76.6%)** | **72/77 (93.5%)** |
| Attempts / failed attempts | 77 / 13 | 77 / 13 | 98 / 39 | 82 / 10 |

- **Perception oracle (exact fruit centres).** This is the upper bound for a perfect detector with the same policy, 8 fruit above the full method. Six of them come from seed 30458, where the full run stopped after a retraction failure (section 5.1). With perfect positions the oracle still has 9 insertion collisions, against 8 for the full method. The remaining gap is mostly the variability of contact events between runs, not systematic perception error.
- **Right camera only.** The end-to-end result is the same as with two cameras, although the right camera misses 7 fruit at the start. Six of those seven were detected and harvested later in the episode. Removing a fruit uncovers the ones behind it, and the policy observes again after every attempt. The seventh was lost to a manipulation failure. On these plants, re-observation compensates for most of the single camera's blind spots. The second camera still raises detection from 70 to 76 of 77 fruit at the start, and from 95.7% to 99.9% offline. It reduces the number of observe-act cycles needed before a hidden fruit appears.
- **No re-observation during insertion.** The policy moves to the initial estimate without re-detecting the fruit before the two insertion segments. The total drops by 5 fruit, but one run dominates: on seed 17891 the planner could not find any path from the arm's configuration after the first delivery. The next 23 attempts were rejected as infeasible before moving. Excluding that plant, this variant collects 58/65 against 52/65 for the full method. This ablation therefore shows **no measurable benefit of in-insertion refinement**. Given a 2 mm median localisation error, the initial estimate is already accurate enough. A planner deadlock like the one on 17891 can happen in any configuration and is a robustness issue of its own.

**How to read these numbers.** Each cell is one episode. Single events change a plant's result by several fruit: a retraction failure that ends the episode, or a planner deadlock. Differences of a few fruit between configurations are within run-to-run variation. The two conclusions that hold across plants are the following. First, perception is not the bottleneck: one undetected fruit out of 77 at the start, none lost to detection. Second, contact during insertion and retraction is: 10 of the 13 failed attempts of the full method, and 9 of the oracle's 10. Repeating each configuration several times per plant would be needed to rank the end-to-end variants with confidence.
