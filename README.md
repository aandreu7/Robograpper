# Robograpper

**Autonomous tomato harvesting from two RGB-D views in NVIDIA Isaac Sim.** A Franka Panda identifies individual fruit, selects a reachable grasp, detaches the fruit with its fingers and deposits it in a basket. During operation, the controller has access to calibrated images, optical depth, robot proprioception and a known basket drop point. It does not receive fruit identities, object poses, instance masks or a count of the fruit on the plant.

[![Four simultaneous simulated harvests](examples/harvest-preview.jpg)](examples/harvest-montage.mp4)

**[Watch the four-seed demonstration (MP4)](examples/harvest-montage.mp4).** The panels show separate episodes with 6, 8, 10 and 12 fruit, different field slots, lighting and observer viewpoints. The observer records one frame per 48 controller physics steps, played at 15 fps (12× at 60 Hz). Its images are not policy inputs.

## Why harvesting is a manipulation problem

A tomato centre is a useful target, but knowing it does not tell a robot how to harvest the fruit. Leaves obscure the approach; two fruit can overlap in one image; a reachable pre-grasp can lead to a wrist limit during insertion. Even a well-aligned grasp can slip as the stem breaks. Robograpper addresses these as distinct, measurable problems: multi-view localization, feasible approach selection, physical grasp and withdrawal, and verification of delivery.

## From pixels to basket

1. **Localize.** Each fixed camera proposes fruit regions from colour and shape. A learned random forest scores the proposals; three regression forests correct the surface-to-centre offset estimated from depth. Calibration maps the estimates into metres in a common frame. Nearby estimates from opposite cameras are fused.
2. **Select and plan.** The policy ranks visible targets by attempt count and distance to the robot. It fits a canopy axis and builds approximate collision obstacles from the observed fruit. It checks inverse kinematics at both ends of a proposed insertion before sending a pre-grasp trajectory to cuMotion.
3. **Align and detach.** Fresh observations refine the target during insertion. If the fingers occlude the target, the controller retains the last associated observation rather than switching fruit. It closes the physical gripper and reverses the recorded insertion through the same joint configurations.
4. **Transport and release.** Finger aperture provides a retention check. The robot plans to the known basket drop point, checks its predicted pad position using forward kinematics, opens the fingers and returns. Another observation starts the next attempt.

The simulator still needs ground truth to construct the environment, generate *training* labels and optionally score an episode. Those operations are separate from the visual policy. The runner disables the reference controller's fruit-state queries in visual mode.

## Results

**End-to-end criterion:** after the policy stops and physics settles for 180 steps, an independent evaluator counts fruit inside the basket, with horizontal clearance for the fruit radius and linear speed below 0.05 m/s. A gripper-open command alone does not count.

| Evaluation plant | Fruit | Visual controller | Privileged reference |
|---|---:|---:|---:|
| Original plant, seed 27 | 10 | 7 | 9 |
| Randomized plant, seed 10149 | 8 | 7 | 0 |
| Randomized plant, seed 11012 | 10 | 9 | 0 |
| Randomized plant, seed 17891 | 12 | 12 | 1 |
| **Fruit at rest in basket** | **40** | **35 (87.5%)** | **10 (25.0%)** |

These are four paired simulation episodes ([counts](examples/basket_counts.csv)), not a population-wide success estimate. The privileged reference uses a different approach and recovery strategy: on the randomized plants it frequently failed to find a new approach after an unsuccessful attempt. The table compares complete controllers, not the value of privileged sensing in isolation. The demonstration uses separate field layouts: its final basket counts, in panel order, were **6/6, 2/8, 10/10 and 12/12**.

**Localization alone:** the forests were trained on 500 paired scenes. On 100 scenes from a separate seed range (10027–10126), the two-camera detector matched 1,050 of 1,051 labelled fruit within 20 mm, with one false positive. With only the right camera it matched 1,006. This measures localization on the same synthetic scene generator; it does not establish performance on real crops, fruit damage or field throughput.

## Run a harvest

Tested with Python 3.12 and Isaac Sim 6.2.0 on Linux. Use an RTX-capable system and the [Isaac Sim Python installation instructions](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html). The first scene load needs access to NVIDIA's Franka assets. FFmpeg is required only for recording or composing video.

From the repository root, with the Isaac Sim environment active:

```bash
python validation/compare_picking.py --mode visual --seed 17891 --fruits 12 \
  --output training_runs/visual_17891.json
```

The JSON records each attempted target, the controller's outcome and the final basket audit. Use `--no-score` to omit the post-episode fruit inspection entirely. Use `--mode privileged` with the same seed and fruit count to run the reference policy. Omitting `--fruits` selects the original ten-fruit plant; randomized plants support 6–15 fruit.

## Try perception without starting Isaac Sim

Two paired captures are included in [`examples/scenes/`](examples/scenes/). Each view contains `rgb.png`, metric depth in `geometry.npz` and camera calibration in `labels.json`. The files also contain ground truth for evaluation; inference reads only colour, depth, camera intrinsics and the camera-to-world transform.

```bash
# Requires NumPy, SciPy and OpenCV with the ml module.
python training/evaluate_harvest_centers.py --model models/harvest_centers \
  --scene examples/scenes/seed_10027
```

This prints 11 detections for the supplied example. Each prediction contains `world_m` (`x, y, z` in metres), `score` and the contributing `views`. The four compressed OpenCV forests are versioned in [`models/harvest_centers/`](models/harvest_centers/); no full dataset, training checkpoint download or retraining is required.

## Generate data and record new examples

```bash
# Capture paired RGB-D views and training labels.
python data_collection/capture_tomato_dataset.py --samples 10 --seed 27 \
  --output data/datasets/local_pilot

# Record one episode. Field slot is row, column; azimuth controls only the observer.
python validation/compare_picking.py --mode visual --seed 10149 --fruits 8 \
  --field-slot 1 4 --azimuth -78 --video training_runs/clips/10149.mp4 \
  --output training_runs/clips/10149.json
```

To recreate the montage, record clips named `27.mp4`, `10149.mp4`, `11012.mp4` and `17891.mp4`, then run `scripts/compose_demo.sh training_runs/clips training_runs/montage.mp4`. The four recordings use `(fruit count, row, column, azimuth)` values `(6, 0, 1, -117)`, `(8, 1, 4, -78)`, `(10, 2, 7, -122)` and `(12, 1, 2, -85)`, respectively.

| Directory | Contents |
|---|---|
| [`simulation/`](simulation/) | Procedural plants, sensors, visual harvest policy and privileged reference |
| [`data_collection/`](data_collection/) | Synchronized RGB-D capture and synthetic labels |
| [`training/`](training/) | Proposal scoring, metric centre regression and RGB-D neural baseline |
| [`validation/`](validation/) | Whole-episode runner, independent basket audit and observer recording |
| [`examples/`](examples/) | Demonstration, two RGB-D scenes and evaluation counts |
