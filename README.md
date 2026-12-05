# HematoDETR: A Novel DETR Model for Peripheral Blood Smear Images

Official PyTorch implementation of **HematoDETR**, accepted at the **11th International Conference on Computer Vision & Image Processing (CVIP) 2026**.

**Authors:** Mayank Srivastava (IISER Bhopal) and Anabik Pal (IISER Berhampur)

## Overview

HematoDETR adapts RT-DETR with an HGNetv2-L backbone, multi-scale hybrid feature interaction, IoU-aware object query selection, and a dynamically class-weighted Hungarian matching loss to detect Red Blood Cells (RBCs), White Blood Cells (WBCs), and Platelets in peripheral blood smear microscopy images at 1024x1024 resolution.

### Key Results on TXL-PBC

| Model | mAP50 | mAP50-95 | Precision | Recall | F1-Score | Platelet F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HematoDETR (RT-DETR + HGNetv2-L)** | **0.992** | 0.857 | **0.991** | 0.924 | 0.956 | **0.999** |
| YOLOv11s | 0.984 | **0.858** | 0.959 | 0.955 | **0.957** | 0.932 |
| Faster R-CNN (ResNet-101) | 0.972 | 0.804 | 0.889 | 0.976 | 0.931 | 0.870 |
| Faster R-CNN (ResNet-50) | 0.969 | 0.798 | 0.884 | **0.978** | 0.929 | 0.867 |

## Repository Structure

```text
├── configs/                 # YAML configurations for HematoDETR, baselines, and experiments
├── hematodetr/
│   ├── data/                # TXL-PBC dataset loader, 1024x1024 transforms, noise injection, COCO export
│   ├── models/              # HGNetv2/ResNet backbones, HematoDETR, DETR variants, dynamic loss, baselines
│   ├── engine/              # Differential-LR AdamW trainer, COCO-style evaluator, Wilcoxon test
│   └── utils/               # Box operations, NMS-free decoding, seeding, qualitative plotting
└── scripts/                 # CLI scripts for dataset setup, training, evaluation, ablations, and latency
```

## Installation

Python 3.10 or newer with PyTorch and CUDA is recommended.

```bash
git clone https://github.com/Mayank-Srivastava-21/HematoDETR.git
cd HematoDETR
pip install -r requirements.txt
pip install -e .
```

For RF-DETR comparison experiments, install the optional extra:

```bash
pip install rfdetr
```

## Dataset Setup (TXL-PBC)

Download the publicly available **TXL-PBC** dataset (1,260 images; 18,143 boxes across `WBC`, `RBC`, and `Platelet`) from the official repository (`lugan113/TXL-PBC_Dataset` or Figshare DOI `10.6084/m9.figshare.27073186`) and place it under `data/TXL-PBC/`.

Verify the 7:2:1 splits (882 train / 252 val / 126 test) or create them from a flat folder:

```bash
python scripts/prepare_dataset.py --data_dir ./data/TXL-PBC
```

## Quickstart

### 1. Train HematoDETR

```bash
python scripts/train.py --config configs/hematodetr.yaml --data_dir ./data/TXL-PBC
```

To train competing DETR or CNN baselines:

```bash
python scripts/train.py --config configs/detr_baselines.yaml --data_dir ./data/TXL-PBC --architecture detr --backbone resnet101 --output_dir ./outputs/detr_r101
python scripts/train.py --config configs/detr_baselines.yaml --data_dir ./data/TXL-PBC --architecture deformable_detr --backbone resnet50 --output_dir ./outputs/deformable_r50
python scripts/train.py --config configs/detr_baselines.yaml --data_dir ./data/TXL-PBC --architecture faster_rcnn_r50 --output_dir ./outputs/frcnn_r50
python scripts/train.py --config configs/detr_baselines.yaml --data_dir ./data/TXL-PBC --architecture yolov11s --output_dir ./outputs/yolov11s
```

### 2. Evaluate and Run Noise Robustness Suite

Evaluate a checkpoint on clean test images, all Gaussian ($\sigma \in \{0.05, \dots, 0.25\}$) and Salt & Pepper ($5\%\text{--}20\%$) corruptions, and run paired Wilcoxon signed-rank tests against a baseline:

```bash
python scripts/evaluate.py \
  --data_dir ./data/TXL-PBC \
  --checkpoint ./outputs/hematodetr/best.pt \
  --compare_checkpoint ./outputs/yolov11s/weights/best.pt \
  --compare_architecture yolov11s \
  --run_noise_suite \
  --output_dir ./outputs/eval_robustness
```

### 3. Ablation, Data Efficiency, Latency, and Qualitative Figures

```bash
# Dynamic class-weighted loss ablation (Table 6)
python scripts/train.py --config configs/hematodetr.yaml --data_dir ./data/TXL-PBC --disable_dynamic_weights --output_dir ./outputs/hematodetr_unweighted

# Limited training data benchmark (Table 5: 15%, 30%, 50%, 75%, 90%)
python scripts/train_data_fractions.py --data_dir ./data/TXL-PBC --architecture rt_detr --backbone hgnetv2_l

# Batch-size-1 inference latency benchmark (Section 4.7)
python scripts/benchmark_latency.py --data_dir ./data/TXL-PBC --checkpoint ./outputs/hematodetr/best.pt

# Qualitative comparison panels (Figure 2: Blue=RBC, Green=WBC, Red=Platelet)
python scripts/visualize.py --data_dir ./data/TXL-PBC --hematodetr_ckpt ./outputs/hematodetr/best.pt --yolo_ckpt ./outputs/yolov11s/weights/best.pt
```

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{srivastava2026hematodetr,
  title={HematoDETR: A Novel DETR Model for Peripheral Blood Smear Images},
  author={Srivastava, Mayank and Pal, Anabik},
  booktitle={Proceedings of the 11th International Conference on Computer Vision \& Image Processing (CVIP)},
  year={2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
