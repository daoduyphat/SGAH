# SG-PANet: Structurally-Guided Asymmetric Hybrid Network for Medical Image Segmentation

Official repository for **SG-PANet** (*Structurally-Guided Asymmetric Hybrid Network*), accompanying the submitted manuscript by Phat Dao Duy, Quang Tiep Tran, Ha An Nguyen, Thuc Pham Ngoc, and Nguyen Quoc Khanh Le (*IEEE Journal of Biomedical and Health Informatics*).

SG-PANet addresses two distinct clinical segmentation tasks: crowded histopathology nuclei separated by narrow 1–2 px intercellular clefts (**CoNIC 2022**), and dermoscopic skin lesions with irregular margins, hair occlusions, lens vignetting, and cross-device shift (**ISIC 2018**, **ISIC 2016 → PH2**). On 256×256 inputs, the network uses **9.42M parameters** and **14.86 GFLOPs** (87.6% fewer parameters and 59.0% fewer FLOPs than the 75.88M / 36.23 GFLOPs SGD-Net baseline).

---

## 1. Proposed Contributions

1. **Dual-Stream Encoder & Asymmetric Hybrid U-Net++ Decoder:**
   A dual-stream encoder pairs an ImageNet-pretrained hierarchical Vision Transformer (`MiT-B0`, `SR_RATIOS = [2, 2, 2, 1]`) with a parallel two-layer convolutional High-Resolution Stem (`HR-Stem`, strides `1` and `2`, 64 channels at 128×128 / $H/2$). In the nested U-Net++ decoder, full 3×3 Spatial Decoder Blocks (`SDB`) are reserved for Level 0 (128×128), while deeper semantic stages (Levels 1–3, 64×64 to 16×16) use Spatial Ghost Bottlenecks (`Ghost Decoder Blocks`, `GDB`, expansion factor `2`). The encoder adapters, bottleneck, guidance branch, decoder blocks, and output heads use `InstanceNorm2d` and `LeakyReLU`.

2. **High-Resolution Structural Guidance & Adaptive Residual Boundary Gate (`HR-SGE` + `SGDC` + `ABG`):**
   `HR-SGE` aligns half-resolution stem features ($x^{0,0}$, 128×128) with upsampled bottleneck context ($x_{\text{context}}^{4,0}$, $8\times 8 \to 128\times 128$) through an Edge Enhancer (3×3 convolution + fixed first-order Sobel gradients) and a depthwise Bottleneck Refiner, outputting a 16-channel guidance tensor $G$ (for 5 `SGDC` skip-conditioning stages with 7×7, 4-head dynamic kernels) and a 1-channel boundary map $E$. To reduce boundary bleed and false nuclear merging, `ABG` fuses predicted boundary cues into `CBAM`-filtered Multi-Scale Feature Aggregation (`MFA`) features using a zero-initialized learnable scalar $\alpha$ ($F_{\text{gated}} = F_{\text{cbam}} + \alpha \cdot \text{Gate}([F_{\text{cbam}}, \sigma(E_{\text{raw}})])$, $\alpha_{\text{init}} = 0$) instead of multiplicative gating $F \odot (1 + \text{Gate})$.

3. **Compact Multi-Scale Context (`CMSC`) & Dual-Pooling Channel Attention (`DP-SE`):**
   At the 8×8 bottleneck, `CMSC` combines a 1×1 branch with two depthwise 3×3 branches using small dilation rates ($r \in \lbrace 1, 2 \rbrace$) rather than large-dilation ASPP ($r \ge 4$) to limit spatial gridding. `DP-SE` runs `AdaptiveAvgPool2d` and `AdaptiveMaxPool2d` in parallel through a shared MLP (reduction ratio `4`), retaining peak responses of small nuclei (≤ 0.1% area) while suppressing dermoscopic vignetting.

4. **Multi-Task Morphological Boundary Supervision:**
   The model is trained with composite supervision $L_{\text{total}} = L_{\text{seg}} + \lambda L_{\text{edge}}$ ($\lambda = 0.5$) using 3-px morphological boundary targets and optional auxiliary deep supervision ($w_{\text{aux},2} = 0.2$, $w_{\text{aux},3} = 0.3$).

---

## 2. Architecture Overview

<p align="center">
  <img src="architecture/SG-PANet.png" alt="SG-PANet Overall Architecture" width="96%"/>
  <br/>
  <sub><b>Figure 1:</b> Overall SG-PANet architecture: Dual-Stream Encoder (HR-Stem + MiT-B0 + CMSC), HR-SGE and 5-stage SGDC skip conditioning, Asymmetric Hybrid U-Net++ Decoder (SDB + GDB), and MFA + CBAM + ABG refinement head.</sub>
</p>

<p align="center">
  <img src="architecture/SGE.png" alt="HR-SGE Module Schematic" width="94%"/>
  <br/>
  <sub><b>Figure 2:</b> High-Resolution Structural Guidance Extractor (HR-SGE) fusing shallow features (<i>x</i><sup>0,0</sup>) and upsampled bottleneck context (<i>x</i><sub>context</sub><sup>4,0</sup>) through Edge Enhancer (Conv 3×3 + Sobel) and Bottleneck Refiner to output 16-channel guidance <i>G</i> and 1-channel edge map <i>E</i>.</sub>
</p>

<p align="center">
  <img src="architecture/SGDC.png" alt="SGDC Module Schematic" width="94%"/>
  <br/>
  <sub><b>Figure 3:</b> Structurally-Guided Dynamic Convolution (SGDC) block combining stage-<i>i</i> encoder features (<i>x<sub>i</sub></i>) and aligned guidance <i>G</i> to produce spatial gates, channel weights, and 4-head 7×7 dynamic kernels followed by a depthwise FFN block.</sub>
</p>

| Component | Resolution / Channels | Role in SG-PANet |
| :--- | :--- | :--- |
| `HR-Stem` | 128×128 ($H/2$), 64 ch | Two 3×3 convs (strides 1, 2) + `InstanceNorm2d` + `LeakyReLU` preserving fine spatial cues |
| `MiT-B0` + Adapters | 64×64 to 8×8 ($H/4$ to $H/32$), `[64, 128, 256, 512]` | Pretrained transformer (`SR_RATIOS = [2, 2, 2, 1]`) + 1×1 adapters |
| `CMSC` | 8×8, 512 ch | 1×1 conv + two `DWConv` 3×3 branches ($r \in \lbrace 1, 2 \rbrace$), residual sum |
| `HR-SGE` | 128×128, `G` (16 ch), `E` (1 ch) | 3×3 conv + fixed Sobel gradient filters and depthwise refiner |
| `SGDC` (Stages 0–4) | 128×128 to 8×8 | Dynamic 7×7 kernels (4 heads) + spatial/channel gating on skip paths |
| `SDB` / `GDB` | Level 0 (128×128) / Levels 1–3 (64×64 to 16×16) | Full 3×3 convs at Level 0 (8.64 GFLOPs); Ghost bottlenecks at Levels 1–3 (3.12 GFLOPs) |
| `DP-SE` | Channel-wise | Parallel `AvgPool` + `MaxPool` with a shared MLP (reduction 4) inside `SDB` and `GDB` |
| `MFA` + `CBAM` + `ABG` + `Refine` | 128×128 → 256×256 | Node fusion ($x^{0,2..4}$), `CBAM`, zero-init residual boundary gate ($\alpha$), 2× upsample + 3×3 refinement |

---

## 3. Datasets & Preprocessing

| Dataset | Clinical Task | Sample Split | Resolution | Inference Threshold ($\tau$) |
| :--- | :--- | :--- | :---: | :---: |
| CoNIC 2022 | Binary Colorectal Nuclei Segmentation | 4,981 total (3,486 train / 498 val / 997 test) | 256×256 | $\tau = 0.50$ |
| ISIC 2016 → PH2 | Zero-Shot Cross-Dataset Dermoscopy | 900 train (ISIC 2016) → 200 test (PH2) | 256×256 | $\tau = 0.85$ (calibrated) / 0.50 (raw) |
| ISIC 2018 | Skin Lesion Segmentation | 2,594 total (5-fold CV, 80/20 per fold) | 256×256 | $\tau = 0.50$ |

- **Boundary Target Generation:** 3-px boundary ribbons derived from binary masks using a 3×3 structuring element: $Y_{\text{edge}} = \text{Dilate}(Y, B_{3\times 3}) - \text{Erode}(Y, B_{3\times 3})$.
- **Paper Training Protocol:** Images and masks are resized to 256×256 with synchronized flips ($p = 0.5$), rotations, and elastic deformations plus intensity jitter. Models are trained for 100 epochs using `AdamW` (`lr = 1e-4`, `weight_decay = 1e-4`, `CosineAnnealingLR` down to `1e-6`, batch size 8). *(Note: `dataset.py` uses Albumentations for resizing, H/V flips with `p = 0.5`, and ±20° rotation.)*

<p align="center">
  <img src="figs/dataset_samples.png" alt="Dataset Samples Across CoNIC 2022, ISIC 2016, PH2, and ISIC 2018" width="96%"/>
  <br/>
  <sub><b>Figure 4:</b> Representative input images (top), ground-truth binary masks (middle), and generated 3-px morphological boundary ribbons (bottom) across CoNIC 2022, ISIC 2016, PH2, and ISIC 2018.</sub>
</p>

---

## 4. Experimental Results

### 4.1 CoNIC 2022 & Zero-Shot Cross-Dataset Transfer (ISIC 2016 → PH2)

| Dataset | Method | Acc (%) ↑ | Dice (%) ↑ | IoU (%) ↑ | PQ (%) ↑ | HD95 (px) ↓ | Params (M) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CoNIC 2022 | U-Net | 94.87 | 78.36 | 66.39 | 64.41 | 10.28 | 7.78 |
| | V-Net | 94.37 | 81.20 | 68.98 | 53.33 | 11.15 | 11.84 |
| | R50-UNet | 94.39 | 81.78 | 69.74 | 54.40 | 10.82 | 33.69 |
| | Att-UNet | 94.94 | 79.44 | 66.11 | 65.28 | 9.63 | 7.88 |
| | Swin-UNETR | — | 70.07 | 55.56 | 51.59 | — | **6.29** |
| | UNETR | — | 71.46 | 57.24 | 52.26 | — | 87.51 |
| | TransUNet | 94.78 | 82.27 | 70.53 | 56.66 | 10.31 | 114.65 |
| | CTO | 94.29 | 80.67 | 67.97 | 67.17 | 10.35 | 62.22 |
| | SGD-Net | 94.33 | 81.16 | 68.81 | **68.79** | 10.29 | 75.88 |
| | **SG-PANet (Ours)** | **95.04** | **83.07** | **71.65** | 58.55 | **9.12** | 9.42 |
| ISIC 2016 → PH2 | MSCA | — | 81.57 | 72.33 | — | — | — |
| *(Zero-Shot)* | FCN | — | 89.40 | 82.15 | — | — | 134.27 |
| | MS-FCN | — | 90.66 | 83.99 | — | — | 134.27 |
| | SBPS | — | 91.84 | 84.30 | — | — | 21.28 |
| | U-Net | 91.70 | 87.05 | 78.67 | — | 21.50 | **7.78** |
| | Att-UNet | 91.57 | 86.38 | 77.83 | — | 23.32 | 7.88 |
| | U-Net++ | 90.24 | 83.78 | 74.23 | — | 28.28 | 9.04 |
| | CTO | 95.32 | 92.56 | 86.60 | — | **12.23** | 62.22 |
| | SGD-Net | 95.12 | 92.93 | 87.29 | — | 14.16 | 75.88 |
| | **SG-PANet (Ours, τ = 0.85)** | **95.47** | **93.19** | **87.78** | — | 16.38 | 9.42 |

> **Threshold Note (ISIC 2016 → PH2):** Uncalibrated inference ($\tau = 0.50$) scores 91.97% Dice and 85.73% IoU on PH2. Post-hoc calibration to $\tau = 0.85$ on a pilot validation split reduces false positives caused by circular aperture vignetting in PH2 without retraining.

### 4.2 ISIC 2018 (5-Fold Cross-Validation)

| Method | Acc (%) ↑ | Dice (%) ↑ | IoU (%) ↑ | HD95 (px) ↓ | Params (M) ↓ | FLOPs (G) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net | 95.16 ± 0.24 | 88.77 ± 0.10 | 81.65 ± 0.21 | 17.07 ± 0.58 | 7.78 | 14.59 |
| Att-UNet | 95.23 ± 0.22 | 88.98 ± 0.09 | 81.90 ± 0.19 | 16.97 ± 0.50 | 7.88 | 12.47 |
| MedT | 86.63 ± 1.70 | 65.70 ± 4.21 | 53.28 ± 5.03 | 39.99 ± 2.19 | **1.40** | **1.85** |
| LeViT-UNet | **96.09 ± 0.13** | 90.49 ± 0.10 | 84.04 ± 0.19 | 12.92 ± 0.50 | 64.23 | 23.57 |
| U-Net++ | 95.20 ± 0.24 | 88.78 ± 0.10 | 81.70 ± 0.20 | 16.76 ± 0.38 | 9.04 | 29.92 |
| DeepLabv3+ | 95.28 ± 0.35 | 89.22 ± 0.19 | 82.41 ± 0.24 | 14.94 ± 0.52 | 59.34 | 65.27 |
| CE-Net | 95.33 ± 0.23 | 89.36 ± 0.16 | 82.52 ± 0.19 | 14.63 ± 0.46 | 29.00 | 8.90 |
| TransUNet | 96.03 ± 0.09 | 90.55 ± 0.19 | 84.10 ± 0.26 | **12.54 ± 0.13** | 114.65 | 37.02 |
| UNet v2 | 95.37 ± 0.22 | 89.46 ± 0.07 | 82.75 ± 0.06 | 14.42 ± 0.33 | 25.15 | 5.40 |
| CTO | 95.87 ± 0.20 | 90.25 ± 0.12 | 83.71 ± 0.17 | 13.17 ± 0.23 | 62.22 | 22.70 |
| VM-UNet V2 | — | **90.79** | 83.31 | — | 17.91 | 4.40 |
| SGD-Net | 95.84 ± 0.18 | 90.18 ± 0.31 | 83.66 ± 0.40 | 13.51 ± 0.40 | 75.88 | 36.23 |
| **SG-PANet (Ours)** | 96.04 ± 0.13 | 90.65 ± 0.39 | **84.34 ± 0.56** | 12.82 ± 0.34 | 9.42 | 14.86 |

### 4.3 Component Ablation Summary (M1 → M7)

| Configuration | Params (M) ↓ | CoNIC Dice (%) ↑ | CoNIC Edge (%) ↑ | PH2 Dice (%) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `M1`: Baseline SGD-Net | 75.88 | 81.61 | 79.40 | 85.70 |
| `M2`: + MiT-B0 Backbone | 12.80 | 80.62 | 79.85 | 88.10 |
| `M3`: + InstanceNorm & LeakyReLU | 12.80 | 81.05 | 80.50 | 90.80 |
| `M4`: + Dual-Pooling SE (`DP-SE`) | 12.95 | 81.60 | 81.70 | 91.45 |
| `M5`: + Compact Context (`CMSC`, $r \in \lbrace 1, 2 \rbrace$) | 13.05 | 81.85 | 82.20 | 91.80 |
| `M6`: + Asymmetric Decoder (`SDB` + `GDB`) | **9.38** | 82.15 | 83.60 | 92.20 |
| `M7`: **+ `ABG` (Full SG-PANet)** | 9.42 | **83.07** | **84.20** | **93.19** |

- **Additional Ablation Findings (Paper):**
  - *Boundary Prior & Loss Weight:* First-order Sobel filters with $\lambda = 0.5$ give lower HD95 on CoNIC (9.12 px) and ISIC 2018 (12.82 px) than No Edge Prior, Scharr, Laplacian, or $\lambda \in \lbrace 0.0, 0.2, 1.0, 3.0 \rbrace$.
  - *Attention Pooling:* `DP-SE` (Avg + Max) improves CoNIC PQ (58.55%) and PH2 Dice (93.19%) over `AvgPool` alone (50.15% / 92.10%) and `MaxPool` alone (51.40% / 89.90%).
  - *Boundary Gating:* `ABG` increases CoNIC PQ to 58.55% (+10.05 over no gating at 48.50%), whereas multiplicative gating $F \odot (1 + \text{Gate})$ lowers PQ to 43.10%.

### 4.4 Qualitative Predictions & Feature Activations

<p align="center">
  <img src="figs/qualitative_comparison.png" alt="Qualitative Predictions and Structural Guidance" width="96%"/>
  <br/>
  <sub><b>Figure 5:</b> Qualitative predictions across CoNIC 2022, ISIC 2018, and PH2 (Zero-Shot): (a) Input Image, (b) Ground Truth, (c) Structural Guidance Map, (d) Predicted Edge Map, and (e) SG-PANet Binary Prediction.</sub>
</p>

<p align="center">
  <img src="figs/cam_visualization.png" alt="Layer-Wise Grad-CAM Feature Progression" width="96%"/>
  <br/>
  <sub><b>Figure 6:</b> Layer-wise Grad-CAM activation progression across CoNIC 2022, ISIC 2018, and PH2 (Zero-Shot): (a) Input, (b) Ground Truth, (c) Encoder Stage-1, (d) CMSC Bottleneck, (e) HR-SGE Guidance, (f) Decoder ABG, and (g) Final Prediction.</sub>
</p>

---

## 5. Repository Structure & Usage

### 5.1 Repository Layout

```text
SR-Net/
├── architecture/                    # Architecture & module schematics
│   ├── SG-PANet.png                 # Overall SG-PANet schematic
│   ├── SGE.png                      # HR-SGE module diagram
│   └── SGDC.png                     # SGDC dynamic conditioning diagram
├── figs/                            # Dataset & result visualizations
│   ├── dataset_samples.png          # Dataset samples, masks, and 3-px boundary ribbons
│   ├── qualitative_comparison.png   # Guidance, edge, and mask predictions
│   └── cam_visualization.png        # Multi-stage Grad-CAM progression
├── datasets/                        # Dataset preprocessing scripts
│   ├── CoNIC/
│   ├── ISIC 2018/
│   └── ISIC2016&PH2/
├── results/
│   └── ablation_study_results.csv   # Ablation configuration table
├── SGDC-main/                       # Original SGE / SGDC reference modules
├── SG-PANet.py                      # SG-PANet model implementation (SGDNet / PANet class)
├── dataset.py                       # PyTorch Dataset & Albumentations transforms
├── train.py                         # Training, 5-fold CV, and evaluation script
├── config.yaml                      # Default data, training, and loss configuration
├── requirements.txt                 # Core Python dependencies
└── README.md
```

### 5.2 Environment Setup

```bash
conda create -n sgpanet python=3.10 -y
conda activate sgpanet

# PyTorch >= 2.1 required for F.interpolate(..., antialias=True) and FlopCounterMode
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install pyyaml matplotlib scipy openpyxl scikit-image
```

### 5.3 Model Usage & Training CLI

Instantiate the network from `SG-PANet.py` (`SGDNet` / `PANet`):

```python
import importlib.util, torch

spec = importlib.util.spec_from_file_location("sg_panet", "SG-PANet.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

model = mod.PANet(num_classes=1, input_channels=3, pretrained=True, deep_supervision=False)
x = torch.randn(1, 3, 256, 256)
seg_logits, edge_logits = model(x)
```

Run training and evaluation with `train.py` (`config.yaml` stores default `data_dirs` and `loss_weights`):

```bash
# 1. ISIC 2018 (5-fold cross-validation)
python train.py --config config.yaml --dataset isic2018 --batch-size 8 --epochs 100 --kfold 5 --edge-weight 0.5 --deep-supervision --threshold 0.5

# 2. ISIC 2016 -> PH2 (Zero-shot cross-dataset evaluation)
python train.py --config config.yaml --dataset cross_dataset --batch-size 8 --epochs 100 --edge-weight 0.5 --deep-supervision --threshold 0.85

# 3. CoNIC 2022 (Binary nuclei segmentation + PQ evaluation)
python train.py --config config.yaml --dataset conic --batch-size 8 --epochs 100 --edge-weight 0.5 --deep-supervision --threshold 0.5 --compute-pq
```

*(Implementation notes: `train.py` currently searches for `PANet.py` rather than `SG-PANet.py` and uses `Adam` + polynomial LR decay rather than `AdamW` + cosine annealing; update `load_model_class()` in `train.py`, `config.yaml` `data_dirs`, and hardcoded paths in `datasets/*/prepare_*.py` before running end-to-end training. Also note that `FlopCounterMode` / `thop` measure ~39–40 GFLOPs on `SG-PANet.py` directly due to dynamic 7×7 unfold operations.)*

---

## 6. References

1. **SGD-Net / SGDC:** Shi, B., Zhu, W.-P., & Swamy, M. N. S. *SGDC: Structurally-Guided Dynamic Convolution for Medical Image Segmentation.* MIDL, PMLR vol. 315, pp. 989–1003, 2026.
2. **SegFormer:** Xie, E., et al. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS, 2021.
3. **GhostNet:** Han, K., et al. *GhostNet: More Features from Cheap Operations.* CVPR, 2020.
4. **UNet++:** Zhou, Z., et al. *UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation.* IEEE Transactions on Medical Imaging, vol. 39, no. 6, pp. 1856–1867, 2020.
5. **Instance Normalization:** Ulyanov, D., Vedaldi, A., & Lempitsky, V. *Instance Normalization: The Missing Ingredient for Fast Stylization.* arXiv:1607.08022, 2016.
6. **CBAM:** Woo, S., et al. *CBAM: Convolutional Block Attention Module.* ECCV, 2018.
7. **Squeeze-and-Excitation:** Hu, J., Shen, L., & Sun, G. *Squeeze-and-Excitation Networks.* CVPR, 2018.
8. **CoNIC Challenge:** Graham, S., et al. *CoNIC Challenge: Pushing the Frontiers of Nuclear Detection, Segmentation, Classification and Counting.* Medical Image Analysis, vol. 92, p. 103047, 2024.
9. **ISIC 2016 / 2018:** Gutman, D., et al., arXiv:1605.01397, 2016; Codella, N., et al., *Skin Lesion Analysis Toward Melanoma Detection 2018*, arXiv:1902.03368, 2019; Tschandl, P., et al., *Scientific Data*, 2018.
10. **PH2:** Mendonça, T., et al. *PH2: A Dermoscopy Image Database for Research and Benchmarking.* IEEE EMBC, pp. 5437–5440, 2013.
