# SGAH: Structurally-Guided Asymmetric Hybrid Network for Medical Image Segmentation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**SGAH** (Structurally-Guided Asymmetric Hybrid Network) is a lightweight medical image segmentation architecture designed for two challenging clinical modalities: densely crowded colorectal histopathology nuclei separated by narrow 1–2 px intercellular clefts (**CoNIC 2022**), and dermoscopic skin lesions exhibiting irregular margins, hair occlusions, circular lens vignetting, and cross-scanner domain shift (**ISIC 2018**, **ISIC 2016 → PH²**).

At 256×256 resolution, SGAH requires only **9.42M parameters** (**−87.6%** vs. SGD-Net at 76.05M) and **19.62 GFLOPs** (**−45.8%** vs. SGD-Net at 36.23 GFLOPs, 1× MACs convention via `thop`).

---

## 1. Key Contributions

1. **Dual-Stream Encoder & Asymmetric Hybrid U-Net++ Decoder:**
   A dual-stream encoder pairs an ImageNet-pretrained hierarchical Vision Transformer (`MiT-B0`, adapted spatial reduction ratios `SR_RATIOS = [2, 2, 2, 1]`) with a parallel two-layer convolutional High-Resolution Stem (`HR-Stem`, strides `1` and `2`, 64 channels at 128×128 / $H/2$). In the nested U-Net++ decoder, full dual 3×3 Spatial Decoder Blocks (`SDB`) are dedicated to Level 0 (128×128) to preserve crisp contours, while deeper semantic stages (Levels 1–3, 64×64 to 16×16) deploy inverted Ghost Decoder Blocks (`GDB`, expansion factor `2`), cutting deeper-decoder parameters by **75.7%** (3.55M → 0.86M). Encoder adapters, context bottleneck, guidance modules, decoder blocks, and heads use affine `InstanceNorm2d` and `LeakyReLU` to mitigate cross-scanner illumination shift.

2. **High-Resolution Structural Guidance & Adaptive Residual Boundary Gate (`HR-SGE` + `SGDC` + `ABG`):**
   `HR-SGE` fuses half-resolution stem features ($x^{0,0}$, 128×128) with upsampled bottleneck context ($x_{\text{context}}^{4,0}$, 8×8 → 128×128) through an Edge Enhancer (3×3 convolution + fixed first-order Sobel gradient filters) and a depthwise Bottleneck Refiner, producing a 16-channel guidance tensor $G$ (feeding 5 `SGDC` skip-conditioning stages with 4-head 7×7 dynamic kernels) and a 1-channel edge map $E_{\text{raw}}$. `ABG` injects predicted edge cues into `CBAM`-filtered Multi-Scale Feature Aggregation (`MFA`) features via a zero-initialized residual gate ($F_{\text{gated}} = F_{\text{cbam}} + \alpha \cdot \text{Gate}([F_{\text{cbam}}, \sigma(E_{\text{raw}})])$, $\alpha_{\text{init}} = 0$), avoiding the domain-shift amplification of multiplicative gating.

3. **Compact Multi-Scale Context (`CMSC`) & Dual-Pooling Channel Attention (`DP-SE`):**
   At the 8×8 bottleneck, `CMSC` aggregates a 1×1 branch and two depthwise dilated 3×3 branches ($r \in \{1, 2\}$) with a residual shortcut to capture global context without ASPP gridding artifacts. `DP-SE` pairs `AdaptiveAvgPool2d` and `AdaptiveMaxPool2d` through a shared MLP (reduction ratio `4`), retaining compact nuclear peaks while suppressing peripheral dermoscopic vignetting.

4. **Multi-Task Morphological Boundary Supervision:**
   SGAH is optimized with composite supervision $L_{\text{total}} = L_{\text{seg}} + \lambda L_{\text{edge}}$ ($\lambda = 0.5$) using morphological boundary ribbons derived from a 3×3 structuring element ($Y_{\text{edge}} = \text{Dilate}(Y, B_{3\times 3}) - \text{Erode}(Y, B_{3\times 3})$), with optional auxiliary deep supervision ($w_{\text{aux},2} = 0.2$, $w_{\text{aux},3} = 0.3$).

---

## 2. Architecture Overview

<p align="center">
  <img src="architecture/SGAH.png" alt="SGAH Overall Architecture" width="96%"/>
  <br/>
  <sub><b>Figure 1:</b> Overall SGAH architecture: Dual-Stream Encoder (HR-Stem + MiT-B0 + CMSC), HR-SGE and 5-stage SGDC skip conditioning, Asymmetric Hybrid U-Net++ Decoder (SDB at Level 0 + GDB at Levels 1–3), and MFA + CBAM + ABG refinement head.</sub>
</p>

<p align="center">
  <img src="architecture/SGE.png" alt="HR-SGE Module Schematic" width="94%"/>
  <br/>
  <sub><b>Figure 2:</b> High-Resolution Structural Guidance Extractor (HR-SGE) fusing shallow features (<i>x</i><sup>0,0</sup>) and upsampled bottleneck context (<i>x</i><sub>context</sub><sup>4,0</sup>) through Edge Enhancer (Conv 3×3 + Sobel) and Bottleneck Refiner to output 16-channel guidance <i>G</i> and 1-channel edge map <i>E</i><sub>raw</sub>.</sub>
</p>

<p align="center">
  <img src="architecture/SGDC.png" alt="SGDC Module Schematic" width="94%"/>
  <br/>
  <sub><b>Figure 3:</b> Structurally-Guided Dynamic Convolution (SGDC) block combining stage-<i>i</i> encoder features (<i>x<sub>i</sub></i>) and aligned guidance <i>G</i> to generate spatial gates, channel weights, and 4-head 7×7 dynamic kernels followed by a depthwise FFN.</sub>
</p>

| Component | Resolution / Channels | Parameters / Compute | Role in SGAH |
| :--- | :--- | :--- | :--- |
| `HR-Stem` | 128×128 ($H/2$), 64 ch | 0.02M | Two 3×3 convs (strides 1, 2) + `InstanceNorm2d` + `LeakyReLU` preserving fine spatial cues |
| `MiT-B0` + Adapters | 64×64 to 8×8 ($H/4$–$H/32$), `[64, 128, 256, 512]` | 3.10M + 0.18M | Pretrained transformer (`SR_RATIOS = [2, 2, 2, 1]`) + 1×1 channel adapters |
| `CMSC` | 8×8, 512 ch | 0.40M | 1×1 conv + two `DWConv` 3×3 branches ($r \in \{1, 2\}$) with residual shortcut |
| `HR-SGE` | 128×128, `G` (16 ch), `E` (1 ch) | 0.09M | 3×3 conv + fixed Sobel gradient filters and depthwise refiner |
| `SGDC` (Stages 0–4) | 128×128 to 8×8 | 3.77M | Dynamic 7×7 kernels (4 heads) + spatial/channel gating on skip paths |
| `SDB` / `GDB` + Upsample | Level 0 (128×128) / Levels 1–3 (64×64–16×16) | 0.73M + 0.86M + 0.18M | Full 3×3 convs at Level 0 (11.81 GFLOPs); Ghost bottlenecks at Levels 1–3 (0.67 GFLOPs) |
| `DP-SE` | Channel-wise | Inside `SDB` / `GDB` | Parallel `AvgPool` + `MaxPool` with shared MLP (reduction 4) |
| `MFA` + `CBAM` + `ABG` + `Refine` | 128×128 → 256×256 | 0.09M | Node fusion ($x^{0,2..4}$), `CBAM`, zero-init residual boundary gate ($\alpha$), 2× upsample + 3×3 refinement |

---

## 3. Datasets & Training Protocol

| Benchmark | Clinical Task | Sample Split | Resolution | Inference Threshold ($\tau$) |
| :--- | :--- | :--- | :---: | :---: |
| **CoNIC 2022** | Binary Colorectal Nuclei Segmentation | 4,981 total (3,486 train / 498 val / 997 test) | 256×256 | $\tau = 0.50$ |
| **ISIC 2016 → PH²** | Zero-Shot Cross-Dataset Dermoscopy | 900 train / 379 val (ISIC 2016) → 200 test (PH²) | 256×256 | $\tau = 0.85$ (calibrated) / $0.50$ (raw) |
| **ISIC 2018** | Skin Lesion Segmentation (5-Fold CV) | 3,694 pooled total (72% train / 8% val / 20% test per fold, seed 42) | 256×256 | $\tau = 0.50$ |

- **Morphological Boundary Targets:** Computed from binary masks via a flat 3×3 structuring element: $Y_{\text{edge}} = \text{Dilate}(Y, B_{3\times 3}) - \text{Erode}(Y, B_{3\times 3})$.
- **Unified Training Protocol:** All compared models are trained under an identical 50-epoch protocol (batch size `8`, `AdamW`, `lr = 1e-4`, `weight_decay = 1e-4`, `CosineAnnealingLR` to `1e-6`, $\lambda = 0.5$, single-head supervision) with synchronized random horizontal flips ($p = 0.5$), vertical flips ($p = 0.5$), and rotations ($\pm 20^\circ$, $p = 0.5$).

<p align="center">
  <img src="figs/dataset_samples.png" alt="Dataset Samples Across CoNIC 2022, ISIC 2016, PH2, and ISIC 2018" width="96%"/>
  <br/>
  <sub><b>Figure 4:</b> Representative input images (top), ground-truth binary masks (middle), and morphological boundary targets (bottom) across CoNIC 2022, ISIC 2016, PH², and ISIC 2018.</sub>
</p>

---

## 4. Experimental Results

All unified-protocol baselines were trained and evaluated under the same 50-epoch pipeline. `†` denotes published reference metrics under original protocols. Best scores among unified-protocol models are **bolded**.

### 4.1 CoNIC 2022 (Colorectal Histology Nuclei Segmentation)

| Method | Acc (%) ↑ | Dice (%) ↑ | IoU (%) ↑ | PQ (%) ↑ | HD95 (px) ↓ | Params (M) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net | 94.87 | 82.67 | 71.07 | — | 10.28 | **7.77** |
| V-Net | 94.37 | 81.20 | 68.98 | 53.33 | 11.15 | 9.00 |
| R50-UNet | 94.39 | 81.78 | 69.74 | 54.40 | 10.82 | 40.92 |
| Att-UNet | 94.94 | 82.97 | 71.47 | — | 9.63 | 7.88 |
| TransUNet | 94.78 | 82.27 | 70.53 | 56.66 | 10.31 | 105.32 |
| CTO | 94.29 | 80.85 | 68.39 | — | 10.35 | 62.28 |
| SGD-Net | 94.33 | 81.16 | 68.81 | — | 10.29 | 76.05 |
| **SGAH (Ours)** | **95.04** | **83.07** | **71.65** | **58.55** | **9.12** | 9.42 |
| Swin-UNETR† | — | 70.07 | 55.56 | 51.59 | — | 6.29 |
| UNETR† | — | 71.46 | 57.24 | 52.26 | — | 87.51 |

### 4.2 ISIC 2016 → PH² (Zero-Shot Cross-Dataset Generalization)

| Method | Acc (%) ↑ | Dice (%) ↑ | IoU (%) ↑ | HD95 (px) ↓ | Params (M) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MSCA† | — | 81.57 | 72.33 | — | — |
| FCN† | — | 89.40 | 82.15 | — | 134.27 |
| MS-FCN† | — | 90.66 | 83.99 | — | 134.27 |
| SBPS† | — | 91.84 | 84.30 | — | 21.28 |
| U-Net | 91.70 | 87.05 | 78.67 | 21.50 | **7.77** |
| Att-UNet | 91.57 | 86.38 | 77.83 | 23.32 | 7.88 |
| U-Net++ | 90.24 | 83.78 | 74.23 | 28.28 | 9.05 |
| CTO | 95.32 | 92.86 | 87.15 | **12.23** | 62.28 |
| SGD-Net | 95.12 | 92.39 | 86.51 | 14.16 | 76.05 |
| **SGAH (Ours)** | **95.47** | **93.19** | **87.78** | 16.38 | 9.42 |

> **Threshold Note (ISIC 2016 → PH²):** Even at the default threshold ($\tau = 0.50$), SGAH reaches **91.97% Dice** and **85.73% IoU**. Raising the threshold to $\tau = 0.85$ suppresses low-confidence responses along circular PH² dermatoscope aperture borders without retraining, achieving **95.47% Acc**, **93.19% Dice**, and **87.78% IoU** (16.38 px HD95).

### 4.3 ISIC 2018 (5-Fold Cross-Validation, 12 Unified Models)

Evaluated on all 3,694 pooled ISIC 2018 images (72%/8%/20% train/val/test per fold, seed 42, 50 epochs). FLOPs follow the 1× MACs convention via `thop` at 3×256×256.

| Method | Acc (%) ↑ | Dice (%) ↑ | IoU (%) ↑ | HD95 (px) ↓ | Params (M) ↓ | FLOPs (G) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net | 95.16 ± 0.24 | 88.77 ± 0.10 | 81.65 ± 0.21 | 17.07 ± 0.58 | 7.77 | 14.59 |
| Att-UNet | 95.23 ± 0.22 | 88.98 ± 0.09 | 81.90 ± 0.19 | 16.97 ± 0.50 | 7.88 | 12.47 |
| MedT | 86.63 ± 1.70 | 65.70 ± 4.21 | 53.28 ± 5.03 | 39.99 ± 2.19 | **1.34** | **1.85** |
| LeViT-UNet | **96.09 ± 0.13** | 90.49 ± 0.10 | 84.04 ± 0.19 | 12.92 ± 0.50 | 64.23 | 23.57 |
| U-Net++ | 95.20 ± 0.24 | 88.78 ± 0.10 | 81.70 ± 0.20 | 16.76 ± 0.38 | 9.05 | 29.92 |
| DeepLabv3+ | 95.28 ± 0.35 | 89.22 ± 0.19 | 82.41 ± 0.24 | 14.94 ± 0.52 | 59.34 | 65.27 |
| CE-Net | 95.33 ± 0.23 | 89.36 ± 0.16 | 82.52 ± 0.19 | 14.63 ± 0.46 | 29.00 | 8.90 |
| TransUNet | 96.03 ± 0.09 | 90.55 ± 0.19 | 84.10 ± 0.26 | **12.54 ± 0.13** | 105.32 | 37.02 |
| U-Net V2 | 95.37 ± 0.22 | 89.46 ± 0.07 | 82.75 ± 0.06 | 14.42 ± 0.33 | 25.15 | 5.40 |
| CTO | 95.87 ± 0.20 | 90.25 ± 0.12 | 83.71 ± 0.17 | 13.17 ± 0.23 | 62.28 | 22.70 |
| SGD-Net | 95.84 ± 0.18 | 90.18 ± 0.31 | 83.66 ± 0.40 | 13.51 ± 0.40 | 76.05 | 36.23 |
| **SGAH (Ours)** | 96.04 ± 0.13 | **90.65 ± 0.39** | **84.34 ± 0.56** | 12.82 ± 0.34 | 9.42 | 19.62 |

### 4.4 Progressive Component Ablation (M1 → M7)

| Configuration | Params (M) ↓ | CoNIC Dice (%) ↑ | CoNIC PQ (%) ↑ | CoNIC HD95 (px) ↓ | CoNIC Edge (%) ↑ | PH² Dice (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1`: Baseline SGD-Net | 76.05 | 81.16 | — | 10.29 | — | 92.39 |
| `M2`: + MiT-B0 Backbone | 11.60 | **83.42** | **58.65** | 9.94 | 65.27 | 93.36 |
| `M3`: + IN & LeakyReLU | 11.60 | 82.67 | 57.11 | 11.49 | 65.11 | 92.54 |
| `M4`: + Dual-Pooling SE (`DP-SE`) | 11.67 | 82.73 | 57.29 | 10.36 | 65.46 | **93.80** |
| `M5`: + `CMSC` ($r \in \{1, 2\}$) | 12.07 | 82.77 | 57.62 | 10.57 | **65.62** | 93.17 |
| `M6`: + Asymmetric Decoder (`SDB`+`GDB`) | **9.38** | 82.99 | 57.37 | 10.32 | 65.42 | 92.28 |
| `M7`: **+ `ABG` (Full SGAH)** | 9.42 | 83.07 | 58.55 | **9.12** | — | 93.19 |

- **Modular Ablation Highlights:**
  - *Boundary Prior Operator:* Fixed first-order Sobel kernels achieve the best CoNIC contour accuracy (**9.12 px** HD95), outperforming No Edge Prior (10.30 px), Learnable DWConv 3×3 (10.12 px), Scharr (10.20 px), and Laplacian (10.20 px) with zero extra parameters.
  - *Auxiliary Loss Weight ($\lambda$):* $\lambda = 0.5$ yields the lowest CoNIC HD95 (**9.12 px**) alongside 91.08% Dice / 12.16 px HD95 on ISIC 2018 Fold 0, avoiding edge-head collapse ($\lambda = 0.0$) and over-regularization ($\lambda = 3.0$).
  - *Channel Attention Pooling (`DP-SE`):* Combining `AvgPool + MaxPool` achieves the highest CoNIC PQ (**58.55%**) and zero-shot PH² performance (**93.19%** Dice / **87.78%** IoU), outperforming No Attention, AvgPool-only SE, and MaxPool-only.
  - *Boundary Gating (`ABG`):* Zero-initialized residual `ABG` improves zero-shot PH² Dice by +0.91% (**93.19%**) and CoNIC PQ to **58.55%** over no gating (92.28% / 57.37%) and multiplicative gating (92.21% / 57.65%).

### 4.5 Qualitative Predictions & Feature Activations

<p align="center">
  <img src="figs/qualitative_comparison.png" alt="Qualitative Predictions and Structural Guidance" width="96%"/>
  <br/>
  <sub><b>Figure 5:</b> Qualitative predictions across CoNIC 2022, ISIC 2018, and PH² (Zero-Shot): (a) Input Image, (b) Ground Truth, (c) Structural Guidance Map, (d) Predicted Edge Map, and (e) SGAH Binary Prediction.</sub>
</p>

<p align="center">
  <img src="figs/cam_visualization.png" alt="Layer-Wise Grad-CAM Feature Progression" width="96%"/>
  <br/>
  <sub><b>Figure 6:</b> Layer-wise Grad-CAM activation progression across CoNIC 2022, ISIC 2018, and PH² (Zero-Shot): (a) Input, (b) Ground Truth, (c) Encoder Stage-1, (d) CMSC Bottleneck, (e) HR-SGE Guidance, (f) Decoder ABG, and (g) Final Prediction.</sub>
</p>

---

## 5. Repository Structure & Usage

### 5.1 Repository Layout

```text
SGAH/
├── architecture/                    # Architecture & module schematics
│   ├── SGAH.png                     # Overall SGAH schematic
│   ├── SGE.png                      # HR-SGE module diagram
│   └── SGDC.png                     # SGDC dynamic conditioning diagram
├── figs/                            # Dataset & result visualizations
│   ├── dataset_samples.png          # Dataset samples, masks, and boundary targets
│   ├── qualitative_comparison.png   # Guidance, edge, and mask predictions
│   └── cam_visualization.png        # Multi-stage Grad-CAM progression
├── datasets/                        # Dataset preprocessing scripts
│   ├── CoNIC/
│   ├── ISIC 2018/
│   └── ISIC2016&PH2/
├── results/
│   └── ablation_study_results.csv   # Progressive ablation table (M1-M7)
├── SGDC-main/                       # Original SGE / SGDC reference modules
├── SGAH.py                          # SGAH model implementation
├── dataset.py                       # PyTorch Dataset & Albumentations transforms
├── train.py                         # Training, 5-fold CV, and evaluation script
├── config.yaml                      # Default data, training, and loss configuration
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT License
└── README.md
```

### 5.2 Installation

```bash
git clone https://github.com/daoduyphat/SGAH.git
cd SGAH

conda create -n sgah python=3.10 -y
conda activate sgah

# PyTorch >= 2.1 required for F.interpolate(..., antialias=True) and FlopCounterMode
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 5.3 Model Usage & Training CLI

Instantiate `SGAH` directly from `SGAH.py`:

```python
import torch
from SGAH import SGAH

model = SGAH(num_classes=1, input_channels=3, pretrained=True, deep_supervision=False)
x = torch.randn(1, 3, 256, 256)
seg_logits, edge_logits = model(x)
```

Run training and evaluation with `train.py` (`config.yaml` stores default `data_dirs`, `training`, and `loss_weights`):

```bash
# 1. CoNIC 2022 (Binary nuclei segmentation + PQ evaluation)
python train.py --config config.yaml --dataset conic --batch-size 8 --epochs 50 --edge-weight 0.5 --threshold 0.5 --compute-pq

# 2. ISIC 2016 -> PH2 (Zero-shot cross-dataset evaluation)
python train.py --config config.yaml --dataset cross_dataset --batch-size 8 --epochs 50 --edge-weight 0.5 --threshold 0.85

# 3. ISIC 2018 (5-fold cross-validation)
python train.py --config config.yaml --dataset isic2018 --batch-size 8 --epochs 50 --kfold 5 --edge-weight 0.5 --threshold 0.5
```

> **Note:** Update `data_dirs` in `config.yaml` (and dataset root paths in `datasets/*/prepare_*.py` if preprocessing from raw archives) to match your local paths before running end-to-end training.

---

## 6. References

1. **SGD-Net / SGDC:** Shi, B., Zhu, W.-P., & Swamy, M. N. S. *SGDC: Structurally-Guided Dynamic Convolution for Medical Image Segmentation.* MIDL, PMLR vol. 315, pp. 989–1003, 2026.
2. **SegFormer:** Xie, E., et al. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS, 2021.
3. **GhostNet:** Han, K., et al. *GhostNet: More Features from Cheap Operations.* CVPR, 2020.
4. **UNet++:** Zhou, Z., et al. *UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation.* IEEE Transactions on Medical Imaging, vol. 39, no. 6, pp. 1856–1867, 2020.
5. **Instance Normalization:** Ulyanov, D., Vedaldi, A., & Lempitsky, V. *Instance Normalization: The Missing Ingredient for Fast Stylization.* arXiv:1607.08022, 2016.
6. **CBAM:** Woo, S., et al. *CBAM: Convolutional Block Attention Module.* ECCV, 2018.
7. **Squeeze-and-Excitation:** Hu, J., Shen, L., & Sun, G. *Squeeze-and-Excitation Networks.* IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 42, no. 8, pp. 2011–2023, 2020.
8. **CoNIC Challenge:** Graham, S., et al. *CoNIC Challenge: Pushing the Frontiers of Nuclear Detection, Segmentation, Classification and Counting.* Medical Image Analysis, vol. 92, p. 103047, 2024.
9. **ISIC 2016 / 2018:** Gutman, D., et al., arXiv:1605.01397, 2016; Codella, N., et al., *Skin Lesion Analysis Toward Melanoma Detection 2018*, arXiv:1902.03368, 2019; Tschandl, P., et al., *Scientific Data*, 2018.
10. **PH²:** Mendonça, T., et al. *PH²: A Dermoscopy Image Database for Research and Benchmarking.* IEEE EMBC, pp. 5437–5440, 2013.

---

## License

This project is released under the [MIT License](LICENSE).
