# AdaGeoPT: Adaptive Mesh Neural Solver

**AdaGeoPT** (Adaptive Geometric Physics-enhanced Pre-Training) extends GeoPT with a dual-head architecture for adaptive mesh refinement.

## Overview

This project implements an innovative neural solver that combines "intelligent flow field" prediction with "intelligent mesh" adaptation. By adding a mesh relocation head that predicts node displacements, the model automatically concentrates computational resources on regions with high physical gradients (e.g., shock waves, vortex shedding, free surfaces).

## Architecture

```
Input x → Transolver backbone → [mesh_head] → mesh_disp (3D displacement field)
                            ↓
                      [flow_head] → flow_pred (physics field prediction)
```

- **Mesh Relocation Head**: Predicts spatial displacement vectors, concentrating nodes on high-gradient regions
- **Flow Field Head**: Uses deformed coordinates + latent features for physics prediction

## Key Features

- **Two-stage Decoupled Training**: Phase 1 trains only heads (frozen backbone), Phase 2 joint fine-tuning
- **Mesh Smoothing Regularization**: Laplacian-based loss ensures mesh quality
- **Pre-trained Backbone**: Leverages GeoPT's lifted geometric pre-training

## Experiment Results

| Dataset | GeoPT Baseline | AdaGeoPT V4 | Improvement |
|---------|--------------|-------------|-------------|
| Car-Crash | 0.17953 | 0.17718 | **+1.3%** |
| DTCHull | 0.13037 | 0.12641 | **+3.0%** |
| AirCraft | 0.09775 | 0.06269 | **+35.9%** |
| NASA-CRM | 0.09218 | 0.08404 | **+8.8%** |

## Repository Structure

```
AdaGeoPT/
├── models/               # Model architectures
│   └── adaptive_transolver.py
├── GeoPT_adaptive.py     # Training experiment class
├── run_adaptive.py      # Entry script
├── AdaGeoPT.md          # Design document
├── AdaGeoPT_Experiment_Report.md  # Experiment report
└── scripts/             # Training scripts
```

## Quick Start

```bash
# Car-Crash experiment
python run_adaptive.py \
    --gpu 0 \
    --data_path /path/to/car_crash_npys \
    --loader Car_Crash \
    --task adageopt \
    --dynamics crash \
    --epochs 200 \
    --save_name adageopt_crash_v4
```

## Citation

If you use this code, please cite:

```
AdaGeoPT: Adaptive Mesh Neural Solver
https://github.com/XueZhengHe03/AdaGeoPT
```