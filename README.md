# BiArmDexHands

[![Python 3.9](https://img.shields.io/badge/Python-3.9-3776AB.svg)](https://www.python.org/downloads/release/python-390/)
[![Platform-Linux](https://img.shields.io/badge/Platform-Linux-4EAA25.svg)](https://www.kernel.org/)
[![License-Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

- Version: 1.0.0
- Status: Active Development
- Primary Platform: Linux
- Python: 3.9
- Last Updated: 2026-05-04

## Important Notes

1. Documentation scope: This README is a workspace overview. Refer to subproject READMEs for module-specific details.
2. Environment compatibility: Most workflows are validated on Linux with Python 3.9.
3. WiLoR-mini assets: Hand-tracking weights are downloaded at runtime; see the Hand-Tracking Weights section.
4. Third-party code: Upstream origins and licenses are listed below.

## Quick Navigation

- Basics
  - Project Overview
  - Pipeline Overview
  - Highlights
  - Repository Layout
- Usage
  - Installation
  - Common Workflows
  - Data and Outputs
  - Calibration Notes
- Reference
  - Key Modules
  - Hand-Tracking Weights
  - Subprojects
  - Upstream Origins
  - License and Citation

## Project Overview

BiArmDexHands is a workspace for bimanual dexterous-hand simulation, data generation, teleoperation, and imitation learning. It integrates AnyTeleop retargeting, WiLoR-mini hand detection and 3D estimation weights, DexMimicGen bimanual tasks and datasets, and robosuite/robomimic simulation and training pipelines. The root-level scripts provide consistent entrypoints across these components.

## Highlights

- Monocular hand 3D pose estimation and retargeting
- Bimanual dexterous tasks, data generation, and playback
- Human demonstration collection, visualization, and training config generation
- robomimic training and evaluation

## Demo

![Teleop dexterous hand simulation demo](assert/teleop_dexhand_sim_demo.gif)

## Pipeline Overview

Camera input -> WiLoR-mini hand detection and 3D estimation -> dex-retargeting ->
1) AnyTeleop/robosuite real-time control and collection
2) ManiSkill task teleoperation and data collection
3) DexMimicGen playback and robomimic training

## Repository Layout

- AnyTeleop/: Teleoperation and retargeting (hand detection, dual-hand mode, UDP sender, ManiSkill teleop)
- dexmimicgen/: DexMimicGen environments, dataset download, and training config generation
- robosuite/: Simulation environment and robot models
- robomimic/: Imitation learning framework (DexMimicGen branch)
- apriltag/: AprilTag detection and pose estimation (optional for dual-hand)
- configs/: Training, generation, and evaluation configs
- data/: Examples and demonstrations
- datasets/: Datasets and training outputs
- scripts/: Root-level script entrypoints
- outputs/, logs/: Training and runtime outputs

## Hand-Tracking Weights

WiLoR-mini automatically downloads and loads the following assets (see AnyTeleop/thirdparty/WiLoR-mini/wilor_mini/pipelines/wilor_hand_pose3d_estimation_pipeline.py):

- wilor_final.ckpt: WiLoR 3D hand pose estimator
- detector.pt: YOLO hand detector
- mano_mean_params.npz, MANO_RIGHT.pkl: MANO hand model parameters

Source: HuggingFace repository warmshao/WiLoR-mini.

## Key Modules

### AnyTeleop: Teleoperation and Retargeting

- Single/dual hand modes: AnyTeleop/wilor_mini/teleoperate.py, AnyTeleop/wilor_mini/teleoperate_dual_hands.py
- UDP sender and collection bridge: AnyTeleop/scripts/anyteleop_send_to_collect.py
  - Dual-hand mode, 6D hand root pose, Inspire 12-DoF mapping
  - Optional AprilTag root-pose fusion
  - RealSense (camera_path=rs) and generic cameras

### ManiSkill Tasks

- Entry: AnyTeleop/manitask/teleoperate.py (with data collection)
- Lightweight: AnyTeleop/manitask/teleoperate_without_collect_data.py
- Data pipeline: merge, replay, Zarr conversion (AnyTeleop/manitask/scripts/*.bash)

### DexMimicGen and robomimic

- Dataset download: scripts/download_hf_dataset.py
- Playback: scripts/playback_datasets.py
- Training config generation: scripts/generate_training_config.py
- Training entrypoint: scripts/train.py

## Installation

### 1) Python Environment

```
conda create -n retarget python=3.9
conda activate retarget
```

### 2) Core Dependencies

```
pip install -e ./AnyTeleop
pip install -e ./robosuite
pip install -e ./robomimic
pip install -e ./dexmimicgen

pip install tyro pyyaml sapien==3.0.0b0 pyrealsense2 numpy-quaternion
```

### 3) WiLoR-mini (Bundled)

```
pip install -e AnyTeleop/thirdparty/WiLoR-mini
```

### 4) ManiSkill (Optional)

```
pip install -e AnyTeleop/thirdparty/ManiSkill
pip install open3d urdf_parser_py zarr fpsample
```

## Common Workflows

### 1) DexMimicGen Random Action Demo

```
python scripts/demo_random_action.py --env TwoArmThreadingDexHands --render
```

### 2) Download DexMimicGen Datasets

```
python scripts/download_hf_dataset.py
```

### 3) Playback Datasets

```
python scripts/playback_datasets.py --dataset ./datasets/generated/two_arm_threading.hdf5 --render
```

### 4) robosuite Collection Entrypoint

```
python scripts/collect_human_demonstrations.py \
  --environment TwoArmThreadingDexHands \
  --controller robosuite/robosuite/controllers/config/default/composite/basic_direct_gripper_pos_dual.json \
  --device anyteleop
```

### 5) AnyTeleop UDP Sender (Dual Hand)

```
python AnyTeleop/scripts/anyteleop_send_to_collect.py \
  --host 127.0.0.1 --port 5005 \
  --teleop-dual-hand \
  --teleop-robot-name inspire \
  --teleop-retargeting-type vector \
  --camera-path rs \
  --teleop-hand-conf 0.2
```

### 6) ManiSkill Teleoperation

```
python AnyTeleop/manitask/teleoperate.py --arm xarm7 --hand allegro --hand-type right
```

### 7) Generate Training Configs and Train

```
python scripts/generate_training_config.py \
  --dataset_dir ./datasets \
  --config_dir ./datasets/train_configs/bcrnn_action_dict \
  --output_dir ./datasets/training_results/bcrnn_action_dict

python scripts/train.py --config /path/to/config.json
```

## Data and Outputs

- data/demos/: robosuite demonstrations
- AnyTeleop/manitask/data/: ManiSkill teleoperation data
- datasets/: DexMimicGen datasets and training configs
- logs/, outputs/: Training and evaluation outputs

## Calibration Notes

- Camera focal length: WiLoR-mini uses a scaled focal length; edit AnyTeleop/thirdparty/WiLoR-mini/wilor_mini/pipelines/wilor_hand_pose3d_estimation_pipeline.py.
- Hand scaling: retargeting scaling_factor controls hand size matching.
- Dual-hand AprilTag: AnyTeleop/scripts/anyteleop_send_to_collect.py can enable multi-tag fused 6D root pose.

## Subprojects

- AnyTeleop: Teleoperation and retargeting (see AnyTeleop/README.md)
- DexMimicGen: Bimanual tasks and datasets (see dexmimicgen/README.md)
- robosuite: MuJoCo simulation framework (see robosuite/README.md)
- robomimic: Imitation learning framework (see robomimic/README.md)

## Upstream Origins

This repository includes code and assets from upstream projects. Original licenses and citations are preserved in each subproject.

- AnyTeleop: https://github.com/Ralph-cong/AnyTeleop
- WiLoR-mini: https://github.com/warmshao/WiLoR-mini
- DexMimicGen: https://github.com/NVlabs/dexmimicgen
- robosuite: https://github.com/ARISE-Initiative/robosuite
- robomimic: https://github.com/ARISE-Initiative/robomimic
- apriltag: https://github.com/AprilRobotics/apriltag

## License and Citation

This project is released under the Apache 2.0 License. Third-party dependencies follow their original licenses.
