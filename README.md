<div align="center">

# 🌙 from Dark to Detection

### Edge-Aware Low-Light Image Enhancement for Improved Object Detection

*seeing more, even in the dark*

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![YOLOv8](https://img.shields.io/badge/Detector-YOLOv8x-00a3e0)
![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)
![PSNR](https://img.shields.io/badge/PSNR-20.87_dB-success)
![SSIM](https://img.shields.io/badge/SSIM-0.82-success)

</div>

---

## Overview

Low-light images suffer from sensor noise, low contrast, and severe structural degradation — and the structural cues that disappear in the dark (edges, object boundaries) are exactly what object detectors rely on. Most enhancement methods fix *brightness* but not *structure*, so their gains rarely carry through to downstream detection.

**GESRNet** is a supervised, **single-stage** convolutional network that enhances low-light images while explicitly preserving structure. It is trained on paired low-/normal-light images with a **dual loss** that combines pixel-wise reconstruction with a **Laplacian-based edge loss**, teaching the network to recover both illumination *and* high-frequency detail. Crucially, the goal is not just a prettier image — every output is judged by whether it helps a detector see better.

Unlike multi-stage pipelines that bolt super-resolution onto enhancement, GESRNet stays single-stage and avoids hallucinating synthetic detail, producing structurally consistent, natural enhancements rather than edge patterns that merely flatter edge-based detectors.

---

## Methodology

```text
  Low-light ──▶ GESRNet ──▶ Enhanced ──┬──▶ PSNR / SSIM                         # image quality
                                        └──▶ YOLOv8x ──▶ relative mAP@0.5:0.95   # detection
```

The enhanced output is evaluated on two fronts: standard image-quality metrics against the normal-light ground truth, and downstream object detection with YOLOv8x.

---

## Key Results

### Image quality (LOL test set)

| Method | PSNR (dB) | SSIM |
|--------|----------:|-----:|
| Zero-DCE | 16.57 | 0.59 |
| JSLNet | 28.00 | 0.82 |
| **GESRNet (ours)** | **20.87** | **0.82** |

GESRNet clearly beats the brightness-focused Zero-DCE on both metrics, and matches the far more complex dual-input JSLNet on **SSIM** (structural similarity). JSLNet's higher PSNR comes from a heavier architecture optimized for pixel-wise reconstruction; GESRNet trades a little pixel accuracy for structural fidelity with a single input.

### Object detection (self-referenced protocol)

| Pipeline | Evaluation | mAP@0.5:0.95 |
|----------|------------|-------------:|
| Zero-DCE + ESRGAN + YOLO | Fully supervised (reported) | ~60.0 |
| **GESRNet (ours)** | Self-referenced | **44.35** |

The multi-stage baseline scores higher in absolute terms, but partly because aggressive super-resolution hallucinates high-frequency patterns that inflate edge-based detection. GESRNet's score comes from a deliberately conservative, self-referenced protocol (explained below), making it a stricter and more honest measure of real detection gain.

---

## Architecture

GESRNet is a single-stage CNN built around a global skip connection, so the network only has to learn the *illumination difference* rather than reconstruct the whole image.

```text
            ┌───────────── global skip (interpolated input) ─────────────┐
            │                                                            ▼
 Low-light ──▶ Initial Conv ──▶ Residual Blocks ──▶ CBAM ──▶ Upsample ──▶ Output Conv ──▶ (＋) ──▶ Enhanced
                                                            PixelShuffle×2    Conv 5×5
                                                             + LeakyReLU
```

- **Initial convolution** extracts low-level features.
- **Residual blocks** stabilize training and reduce detail loss.
- **CBAM** (Convolutional Block Attention Modules) emphasize informative regions and edge-related features.
- **PixelShuffle ×2 upsampling** produces smoother illumination transitions and recovers spatial detail.
- **Global skip connection** adds an interpolated copy of the input to the output, letting the network focus on illumination correction.

---

## Loss Function

A weighted dual loss balances brightness correction against structure preservation:

```
L_total = 0.9 · L_mse + 0.1 · L_edge
```

- **L_mse** — pixel-wise reconstruction loss toward the normal-light ground truth.
- **L_edge** — a Laplacian operator applied to both the enhanced output and the ground truth (on the luminance channel), then compared via MSE on the resulting edge maps.

The 10% edge weight was chosen empirically: enough to sharpen contours and boundaries, not so much that color accuracy degrades.

---

## Dataset

Experiments use the **LOL dataset** (Rakshit, 2020) — paired low-/normal-light images from real-world conditions. Low-light images are inputs; their normal-light counterparts are the ground-truth targets. All images are resized and normalized to `[0, 1]`.

| Split | Image pairs | % |
|-------|------------:|---:|
| Training | 350 | 70% |
| Validation | 50 | 10% |
| Testing | 100 | 20% |
| **Total** | **500** | **100%** |

---

## Evaluation Protocol

**Image quality** is measured with **PSNR** (pixel-level fidelity) and **SSIM** (perceptual/structural similarity) against the normal-light references.

**Detection** uses a **self-referenced protocol**, since the dataset has no human-labeled bounding boxes:

1. Run YOLOv8x on the **normal-light** images → treat these detections as the reference (best-case) outputs.
2. Run the same YOLOv8x on the **GESRNet-enhanced** images.
3. Compare the two sets across IoU thresholds **0.50 → 0.95** (step 0.05) and compute a **relative mAP@0.5:0.95**.

This measures how closely enhancement lets the detector approach ideal-illumination performance, rather than inflating scores with synthetic detail.

---

## Training Details

| Setting | Value |
|---------|-------|
| Framework | PyTorch (GPU) |
| Optimizer | Adam |
| Learning rate | 1×10⁻⁵ |
| Epochs | 200 |
| Batch size | 4 (train) · 1 (val/test) |
| Output range | clamped to `[0, 1]` |

---

## Repository Structure

```text
from-dark-to-detection/
├── src/
│   └── main.ipynb         # Main code: GESRNet, training, image-quality & detection evaluation
│
└── model/
    └── GESRNet.pth        # Trained model weights
```

---

## Usage

Open `src/main.ipynb` in Jupyter or Colab and run the cells top to bottom. To skip training and run inference directly, load the trained weights from `model/GESRNet.pth`.

> The LOL dataset is **not** included — download it from [Kaggle](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset) and point the notebook to its location.

---

## Limitations & Future Work

The training set is relatively small (500 pairs), and detection is assessed with a self-referenced strategy (no labeled boxes), which is conservative and may **underestimate** absolute performance. Future work targets larger and more diverse datasets, and integrating enhancement directly with detection in an **end-to-end** framework for real-time low-light deployment.

---

## Team

Developed at **Hacettepe University, Department of Computer Engineering — Software Engineering Research Group**, Ankara, Turkey.

| Name | Student ID |
|------|-----------|
| Erdinç Arıcı | 2210356035 |
| Gazi Kağan Soysal | 2210356050 |
