# On the Effect of Domain-Adversarial Supervision Placement for Cross-Sensor 6D Pose Estimation

This repository contains research code for studying **cross-sensor adaptation in deep learning–based 6D object pose estimation**.
It accompanies our paper on **On the Effect of Domain-Adversarial Supervision Placement for Cross-Sensor 6D Pose Estimation**.

The focus is deliberately on **simple, transparent PyTorch implementations** that make it easy to:
- swap sensors,
- attach domain heads at different network stages,
- and systematically evaluate adaptation behavior.

The code supports both **synthetic multi-sensor data** (Unity Perception) and **real RGB-D datasets**.

---

## Overview

**Task**  
6D object pose estimation from RGB and 3D point clouds under sensor domain shift.

**Key idea**  
Study *where* domain-adversarial supervision (GRL + domain heads) should be attached in a multi-modal fusion network to encourage sensor-invariant representations.

**Core features**
- FFB6D-style bidirectional RGB–point cloud fusion
- Multi-sensor training with true per-sample domain labels
- Flexible domain-head placement
- Distributed training (DDP)
- Synthetic → real and cross-sensor evaluation

---

## Repository Structure
```
src/
├── models/
│ └── ffb6d_style_model.py # FFB6D-inspired multi-stage fusion model
│
├── data/
│ ├── dataset.py # Unity SOLO-format dataset
│ ├── dataset_domain_head.py # Multi-sensor dataset wrapper (domain_id)
│ ├── domain_mix_dataset.py # Interleaving multiple real datasets
│ ├── ycb_video_dataset.py # YCB-Video RGB-D adapter
│ ├── ycb_ev_dataset.py # YCB-Ev RGB-D adapter
│ ├── realsense_ycb_dataset.py # RealSense RGB-D adapter
│ └── azure_kinect_dataset.py # Azure Kinect RGB-D adapter
│
├── utils/
│ └── helpers_and_losses.py # Pose targets, losses, utilities
│
├── train/
│ └──train.py # training script (synthetic)
│ └──train_real_data.py # training script (real)
README.md
requirements.txt
```


---

## Models

### `ffb6d_style_model.py`
FFB6D-inspired multi-stage fusion architecture:
- ResNet-18–style RGB encoder
- PointNet++-style point cloud encoder
- Bidirectional fusion at multiple stages
- Dense per-cell 6D pose prediction
- Optional GRL-based domain discriminators

Domain heads can be attached at:
- image encoder stages
- fusion layers
- deeper task-level features

This is the **main model used in the paper**.

---

## Adaptation Strategies Implemented

### 1. Domain-Adversarial Feature Learning
- Gradient Reversal Layer (GRL)
- Multiple domain heads
- Configurable placement via CLI
- Warm-up scheduling for domain loss

### 2. Intermediate Common Representations
- BEV grids as sensor-agnostic geometric representations
- Shared spatial grids across LiDAR / depth modalities

### 3. Multi-Domain Training
- Joint training on multiple sensors
- True per-sample domain labels
- Interleaving and oversampling strategies

---

## Datasets

### Synthetic (Unity Perception)
- SOLO format
- RGB images + multiple point-cloud sensors
- Used for controlled cross-sensor experiments

### Real RGB-D
Adapters are provided for:
- **YCB-Video**
- **YCB-Ev**
- **RealSense**
- **Azure Kinect**

All real datasets are mapped to a **common output format**:
```python
{
  "image":  Tensor [3,H,W],
  "points": Tensor [N,3(+C)],
  "annos":  List[pose annotations],
  "meta":   Metadata dict,
  "domain_id": int (optional)
}

```

## Example training command
```bash
torchrun --standalone --nproc_per_node=2 train_ffb6d.py \
  --ddp \
  --multi \
  --roots-and-sensors \
    "/path/to/unity_data/train:FOV-Grid_PointCloud;/path/to/unity_data/train:FOV-Random_PointCloud" \
  --use-domain \
  --domain-layers fusion2 \
  --domain-lambda 0.05 \
  --warmup-frac 0.2 \
  --eval-roots-and-sensors \
    "/path/to/unity_data/eval:FOV-Grid_PointCloud|FOV-Random_PointCloud|MID70_PointCloud|ScanLine_PointCloud|Sinus_LIDAR_PointCloud" \
  --epochs 20 \
  --batch 24 \
  --workers 4 \
  --eval-batch 24 \
  --eval-workers 2 \
  --use-amp \
  --seed 46 \
  --run-name domhead_fusion2_seed46
```