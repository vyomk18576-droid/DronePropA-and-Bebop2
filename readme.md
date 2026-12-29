# Multi-Class UAV Propeller Fault Diagnosis Using a Dual-Branch Time-Frequency CNN

An end-to-end, lightweight PyTorch implementation of a **Dual-Branch Time-Frequency Convolutional Neural Network (Dual TF-CNN)** for multi-class Unmanned Aerial Vehicle (UAV) propeller fault diagnosis directly from raw multivariate IMU and motor actuation telemetry—without manual feature engineering.

The architecture is evaluated under a strict **zero-leakage, flight-trial-level Nested 5×5 Stratified Cross-Validation** protocol (25 independent training runs per benchmark) across two public quadrotor datasets: **DronePropA** (Quanser QDrone 2) and **PADRE** (Parrot Bebop 2).

---

## Table of Contents

1. [Overview & Key Highlights](#overview--key-highlights)
2. [Architecture (Dual TF-CNN)](#architecture-dual-tf-cnn)
3. [Datasets & Preprocessing](#datasets--preprocessing)
4. [Zero-Leakage Evaluation Protocol](#zero-leakage-evaluation-protocol)
5. [Experimental Results](#experimental-results)
6. [Repository Structure](#repository-structure)
7. [Installation & Environment Setup](#installation--environment-setup)
8. [Dataset Preparation & Running the Notebooks](#dataset-preparation--running-the-notebooks)
9. [Generated Artifacts](#generated-artifacts)

---

## Overview & Key Highlights

* **Unified Compact Architecture (~0.14–0.15M parameters):** Uses the exact same network topology across both platforms (**146,564** trainable parameters on DronePropA; **141,507** on PADRE Bebop 2) with zero structural changes.
* **Dual-Domain Representation:** Pairs a **Dilated Causal 1D CNN** (temporal dynamics with zero future lookahead) with a parallel **Symmetric 1D CNN** operating on log-compressed one-sided real FFT magnitude spectra, $\log(1 + \vert{}\mathrm{rFFT}(\cdot)\vert{})$.
* **Strictly Leakage-Free Benchmarking:** All windows belonging to a flight recording remain strictly disjoint across outer test, inner validation, and inner training folds. Training-split-only Z-score standardization and training-split-only overlapping window augmentation prevent both temporal and statistical leakage.
* **Comprehensive Preprocessing Ablation (16 Experiments):** Evaluates **1.0 s** and **2.0 s** windows across four signal-processing configurations (`original`, `Hann windowing`, `75% train-only overlap`, and `Hann + 75% train-only overlap`) on both datasets.
* **Strong Unseen-Flight Generalization:** Achieves up to **92.65% (1.0 s) / 92.95% (2.0 s)** 5-model ensemble accuracy on the full 130-flight DronePropA benchmark and **92.78% (1.0 s) / 93.42% (2.0 s)** on PADRE Parrot Bebop 2.

---

## Architecture (Dual TF-CNN)

The network takes paired temporal tensors $X_t \in \mathbb{R}^{C \times T}$ and log-magnitude spectral tensors $X_f \in \mathbb{R}^{C \times (T/2 + 1)}$ and processes them through two parallel residual branches before concatenating their pooled embeddings into a 512-D fused vector.

```text
                        ┌─────────────────────────────────────────────────────────────────────────┐
                        │                    Dilated Causal Time Branch                           │
                        │  ┌────────────── Residual Shortcut: MaxPool1d(4) + Conv1d(1×1, 128) ──┐ │
                        │  │                                                                    ▼ │
                 ┌─────►┼──┴─► Block 1 (Causal, k=7, d=1, 32) ─► Block 2 (k=5, d=2, 64) ─► B3 ─(+)─► ReLU ─► GAP+GMP (256-D) ──┐
                 │      └─────────────────────────────────────────────────────────────────────────┘                             │
UAV Telemetry    │                                                                                                              ▼
Input (C × T) ───┤                                                                                                       Concat (512-D)
                 │      ┌─────────────────────────────────────────────────────────────────────────┐                             ▲
                 │      │                   Symmetric Frequency Branch                            │                             │
                 └─────►│ log(1+|rFFT|) ──┬─► Block 1 (k=7, p=3, 32) ─► Block 2 (k=5, p=2, 64) ─► B3 ─(+)─► ReLU ─► GAP+GMP ────┘
                        │  (C × T/2+1)    │                                                             ▲                       │
                        │                 └── Residual Shortcut: MaxPool1d(4) + Conv1d(1×1, 128) ───────┘                       ▼
                        └─────────────────────────────────────────────────────────────────────────┘                    Linear(512→128)
                                                                                                                      ReLU + Dropout(0.3)
                                                                                                                       Linear(128→K)
                                                                                                                             │
                                                                                                                             ▼
                                                                                                                   Propeller Fault Class
```

### Component Breakdown

| Component | Configuration |
| :--- | :--- |
| **Time Branch (`TimeBranch`)** | 3-stage `CausalConv1d`: $C \to 32 \to 64 \to 128$; kernels $(7, 5, 3)$; dilations $(1, 2, 4)$; left causal padding $(k-1)d = (6, 8, 8)$ |
| **Frequency Branch (`FrequencyBranch`)** | 3-stage symmetric `Conv1d`: $C \to 32 \to 64 \to 128$; kernels $(7, 5, 3)$; paddings $(3, 2, 1)$ |
| **Normalization & Activation** | Channel-wise Layer Normalization (`ChannelLayerNorm`, $\varepsilon = 10^{-5}$) + `ReLU` (preserves causality and avoids cross-flight batch statistics) |
| **Branch Regularization** | Spatial dropout `Dropout1d(0.2)` after Block 1 `ReLU` (before `MaxPool1d(2)`) in both branches |
| **Residual Shortcut (Both Branches)** | `MaxPool1d(kernel_size=4, stride=4)` followed by `Conv1d(C → 128, kernel_size=1)` added to Block 3's CLN output prior to the final `ReLU` |
| **Downsampling & Global Pooling** | `MaxPool1d(2)` after Blocks 1 and 2; Dual Global Pooling (`GlobalAvgPool1d` $\Vert$ `GlobalMaxPool1d`) after Block 3 yielding 256-D per branch |
| **Fusion & Classifier MLP** | Concatenation $[h_t \,\Vert\, h_f] \in \mathbb{R}^{512} \to \mathrm{Linear}(512, 128) \to \mathrm{ReLU} \to \mathrm{Dropout}(0.3) \to \mathrm{Linear}(128, K)$ |
| **Optimizer & LR Schedule** | `AdamW` ($\eta = 10^{-3}$, weight decay $\lambda = 10^{-3}$) with `CosineAnnealingLR` ($T_{\max} = 50$, $\eta_{\min} = 10^{-5}$) |
| **Loss & Training Stability** | `CrossEntropyLoss(label_smoothing=0.05)`, gradient norm clipping (`max_norm=1.0`), mixed-precision (`torch.amp.GradScaler`) |
| **Batch Size / Epochs** | Batch size `256`, `50` epochs per inner fold (best checkpoint selected by minimum validation loss) |
| **Trainable Parameters** | **146,564** (DronePropA, $C=13, K=4$) · **141,507** (PADRE Bebop 2, $C=6, K=3$) |

---

## Datasets & Preprocessing

### 1. Datasets Summary

| Property | DronePropA | PADRE (Parrot Bebop 2) |
| :--- | :--- | :--- |
| **Platform** | Quanser QDrone 2 (1.5 kg) | Parrot Bebop 2 (500 g) |
| **Recordings** | 130 flight trials (`.mat`, `QDrone_data`) | 20 flight files (`.csv`, `Range_data`) → 80 per-arm instances |
| **Sampling Rate ($f_s$)** | 1,000 Hz | 500 Hz |
| **Selected Channels ($C$)** | 13 (Dual IMU: Acc1, Gyro1, Acc2 + 4 Motor Commands) | 6 per arm (3-axis Acc + 3-axis Gyro near propellers A–D) |
| **Classes ($K$)** | 4: `F0` Healthy (40), `F1` Edge Cut (30), `F2` Crack (30), `F3` Surface Cut (30) | 3 (per arm): `0` Healthy (44), `1` Chipped Edge (18), `2` Bent Tip (18) |
| **1.0 s Window ($T$, FFT bins)** | $T = 1000$, $F = 501$ | $T = 500$, $F = 251$ |
| **2.0 s Window ($T$, FFT bins)** | $T = 2000$, $F = 1001$ | $T = 1000$, $F = 501$ |

* **DronePropA Channel Selection:** After pairwise Pearson correlation pruning of collinear telemetry channels, 13 channels are extracted from `QDrone_data` using indices:
  ```python
  target_indices = [29, 30, 31, 26, 27, 28, 35, 36, 37, 46, 48, 50, 52]
  ```
* **PADRE Bebop 2 Per-Arm Reformulation:** Because each 4-propeller fault combination (`0000`–`1122`) appears in only one CSV file ($172.032\text{ s}$, 86,016 samples/channel), each 24-channel flight is decomposed into four 6-channel per-arm streams (80 labeled arms), while grouping all four arms of a CSV file together during splitting so no flight recording is ever shared across train, validation, and test sets. This is done so that we can get one label per window rather than four if we take all 24 channels at once. 

### 2. Spectral Transform, Windowing & Overlap

* **Log-Compressed One-Sided Spectrum:** Each time segment $X_n \in \mathbb{R}^{C \times T}$ is paired with:
  $$\tilde{X}_n = \log\!\left(1 + \left\vert{}\mathrm{rFFT}(w \odot X_n)\right\vert{}\right) \in \mathbb{R}^{C \times (T/2 + 1)}$$
  where $w$ is either a rectangular window (`original` / `overlap`) or a Hann window (`hann` / `both`) to suppress spectral leakage.
* **Window Counts (Non-Overlapping vs. 75% Train-Only Overlap):**
  * **Non-overlapping (`stride = T`):** Used for **all validation and outer test splits**, and for training in non-overlapping variants.
    * **DronePropA:** 9,992 windows (1.0 s) and 4,958 windows (2.0 s) across all 130 flights.
    * **PADRE Bebop 2:** 13,760 windows (1.0 s, 172/arm) and 6,880 windows (2.0 s, 86/arm) across all 80 arms.
  * **75% Overlap (`stride = T / 4`):** Applied **exclusively to inner training splits** (`stride = 250 / 500` on DronePropA; `stride = 125 / 250` on Bebop 2).
    * Full-dataset 75%-overlap window totals are **39,776** (1.0 s) and **19,663** (2.0 s) for DronePropA, and **54,800** (1.0 s, 685/arm) and **27,280** (2.0 s, 341/arm) for PADRE Bebop 2. 

### 3. Normalization & On-the-Fly Training Augmentation

* **Training-Split-Only Z-Score Standardization:** Per-channel mean $\mu_c^{\mathrm{tr}}$ and standard deviation $\sigma_c^{\mathrm{tr}}$ (with floor `< 1e-6` replaced by `1.0`) are computed **strictly on each inner training split** independently for $X_t$ and $X_f$, then applied unchanged to validation and outer test splits.
* **Training-Batch Augmentation:** Applied on-the-fly during training epochs only:
  * **Time Branch:** Random per-channel amplitude scaling $1 + 0.08\,\mathcal{N}(0, 1)$ plus additive Gaussian noise $0.02\,\mathcal{N}(0, 1)$.
  * **Frequency Branch:** Random contiguous frequency-band masking (SpecAugment, zeroing $5\text{--}19$ bins per batch).

---

## Zero-Leakage Evaluation Protocol

Both datasets are evaluated with **Nested 5×5 Stratified Cross-Validation** (25 independent models per experiment):

1. **Outer 5-Fold Split (`random_state=42`):**
   * **DronePropA:** `StratifiedKFold(n_splits=5)` over the 130 flight files (104 development / 26 unseen test files per fold).
   * **PADRE Bebop 2:** `StratifiedGroupKFold(n_splits=5)` grouped by flight CSV file ID (16 development files = 64 arms / 4 unseen test files = 16 arms per fold).
2. **Inner 5-Fold Split (`random_state=100 + outer_fold`):**
   * Each outer development set is partitioned into 5 inner train/validation folds at the flight trial level.
   * Each model is trained for 50 epochs (`torch.manual_seed(42 + run_idx)`) and its **minimum-validation-loss checkpoint** is retained.
3. **Evaluation & 5-Model Probability Ensembling:**
   * All 5 inner checkpoints are evaluated individually on the held-out outer test flights (reported as **Single-Model Test Acc**).
   * Softmax probabilities from the 5 inner checkpoints are averaged to produce the **5-Model Ensemble** prediction on each outer test fold. Out-of-fold ensemble predictions across all 5 outer folds are aggregated to compute the confusion matrix and per-class classification report.

---

## Experimental Results

### Complete Preprocessing & Window-Length Ablation (Nested 5×5 CV)

#### DronePropA (Quanser QDrone 2 — 130 Flights, 4 Classes)

| Window | Variant | Single-Model Acc. (%) | 5-Model Ensemble Acc. (%) | Macro F1 |
| :---: | :--- | :---: | :---: | :---: |
| **1.0 s** | Original | 85.32 ± 1.62 | 87.51 ± 1.67 | 0.8705 |
| **1.0 s** | Hann Window | 85.59 ± 1.59 | 87.82 ± 1.43 | 0.8744 |
| **1.0 s** | 75% Train Overlap | 90.64 ± 1.34 | 92.48 ± 1.09 | 0.9226 |
| **1.0 s** | Hann + 75% Overlap | 90.95 ± 1.18 | **92.65 ± 1.01** | **0.9243** |
| **2.0 s** | Original | 82.27 ± 2.27 | 84.55 ± 2.48 | 0.8400 |
| **2.0 s** | Hann Window | 81.96 ± 2.20 | 84.37 ± 2.34 | 0.8372 |
| **2.0 s** | 75% Train Overlap | 90.72 ± 1.05 | 92.66 ± 1.14 | 0.9236 |
| **2.0 s** | Hann + 75% Overlap | 91.02 ± 0.95 | **92.95 ± 0.68** | **0.9274** |

#### PADRE (Parrot Bebop 2 — 20 Flights / 80 Arms, 3 Classes)

| Window | Variant | Single-Model Acc. (%) | 5-Model Ensemble Acc. (%) | Macro F1 |
| :---: | :--- | :---: | :---: | :---: |
| **1.0 s** | Original | 91.33 ± 3.02 | 92.39 ± 2.81 | 0.9156 |
| **1.0 s** | Hann Window | 91.88 ± 2.80 | **92.78 ± 2.76** | 0.9199 |
| **1.0 s** | 75% Train Overlap | 91.92 ± 3.24 | 92.45 ± 3.53 | 0.9187 |
| **1.0 s** | Hann + 75% Overlap | 92.42 ± 3.17 | 92.60 ± 3.43 | **0.9202** |
| **2.0 s** | Original | 92.25 ± 2.67 | **93.42 ± 2.24** | **0.9281** |
| **2.0 s** | Hann Window | 91.92 ± 2.67 | 93.31 ± 2.18 | 0.9268 |
| **2.0 s** | 75% Train Overlap | 91.80 ± 3.53 | 92.76 ± 3.05 | 0.9197 |
| **2.0 s** | Hann + 75% Overlap | 91.71 ± 3.60 | 92.70 ± 3.04 | 0.9196 |


### Key Takeaways

* **DronePropA (130 flights, shorter dynamic trajectories):** Applying 75% overlap exclusively to inner training folds boosts 5-model ensemble accuracy by **+4.9 to +8.4 percentage points** (`87.51% → 92.65%` at 1.0 s; `84.55% → 92.95%` at 2.0 s) and cuts inter-fold variance (`2.48% → 0.68%` at 2.0 s). Because each inner fold contains 83–84 diverse flights but relatively few non-overlapping 2.0 s windows (~12 batches/epoch at batch size 256), overlap provides shift-invariance across maneuvers and resolves under-training within the 50-epoch schedule.
* **PADRE Bebop 2 (20 flights / 80 arms, long 172 s recordings):** Non-overlapping segmentation already yields 172 windows/arm at 1.0 s and 86/arm at 2.0 s, while each inner training fold spans only 12–13 unique flight files. Quadrupling window density via 75% overlap increases gradient updates per epoch on those same 12–13 flights without adding new flight diversity, slightly increasing inter-fold variance (`2.24% → 3.05%` at 2.0 s) and causing overfitting. Consequently, Hann windowing at 1.0 s (**92.78% ± 2.76%**) and non-overlapping 2.0 s windows (**93.42% ± 2.24%**, Macro F1 **0.9281**) generalize best to unseen flights.

---

## Repository Structure

```text
.
├── 1 sec variation/
│   ├── 1s original/
│   │   ├── bebop2 1s original/
│   │   │   ├── bebop2 original.ipynb
│   │   │   └── *.png (cm, class_report, loss curve, tsne)
│   │   └── dronepropa 1s original/
│   │       ├── dronepropa original.ipynb
│   │       └── *.png (cm, class_report, loss curve, tsne)
│   ├── 1s with hann/
│   │   ├── bebop2 1s with hann/
│   │   │   ├── bebop2 with hann.ipynb
│   │   │   └── *.png (cm, class_report, loss curve, tsne)
│   │   └── dronepropa 1s with hann/
│   │       ├── dronepropa with hann.ipynb
│   │       └── *.png (cm, class_report, loss curve, tsne)
│   ├── 1s with overlap/
│   │   ├── bebop2 1s with overlap/
│   │   │   ├── bebop2 with overlap.ipynb
│   │   │   └── *.png (cm, class_report, loss curve, tsne)
│   │   └── dronepropa 1s with overlap/
│   │       ├── dronepropa with overlap.ipynb
│   │       └── *.png (cm, class_report, loss curve, tsne)
│   └── 1s both hann and overlap/
│       ├── bebop2 1s both/
│       │   ├── bebop2 both.ipynb
│       │   └── *.png (cm, class_report, loss curve, tsne)
│       └── dronepropa 1s both/
│           ├── dronepropa both.ipynb
│           └── *.png (cm, class_report, loss curve, tsne)
│
├── 2 sec variation/
│   ├── 2s original/
│   │   ├── bebop2 2s original/
│   │   │   ├── bebop2 original 2s.ipynb
│   │   │   └── *.png (cm, class_report, loss curve, tsne)
│   │   └── dronepropa 2s original/
│   │       ├── dronepropa original 2s.ipynb
│   │       └── *.png (cm, class_report, loss curve, tsne)
│   ├── 2s with hann/
│   │   ├── bebop2 2s with hann/
│   │   │   ├── bebop2 with hann 2s.ipynb
│   │   │   └── *.png (cm, class_report, loss curve, tsne)
│   │   └── dronepropa 2s with hann/
│   │       ├── dronepropa original 2s with hann.ipynb
│   │       └── *.png (cm, class_report, loss curve, tsne)
│   ├── 2s with overlap/
│   │   ├── bebop2 2s with overlap/
│   │   │   ├── bebop2 with overlap 2s.ipynb
│   │   │   └── *.png (cm, class_report, loss curve, tsne)
│   │   └── dronepropa 2s with overlap/
│   │       ├── dronepropa 2s with overlap.ipynb
│   │       └── *.png (cm, class_report, loss curve, tsne)
│   └── 2s both hann and overlap/
│       ├── bebop2 2s both/
│       │   ├── bebop2 both 2s.ipynb
│       │   └── *.png (cm, class_report, loss curve, tsne)
│       └── dronepropa 2s both/
│           ├── dronepropa 2s both.ipynb
│           └── *.png (cm, class_report, loss curve, tsne)
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation & Environment Setup

Python **3.9+** and a CUDA-capable GPU are recommended (all experiments were executed on Google Colab / Kaggle GPUs).

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate
   ```

3. **Install PyTorch** matching your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   Core dependencies (`requirements.txt`):
   ```text
   numpy>=1.24
   pandas>=2.0
   scipy>=1.10
   scikit-learn>=1.3
   torch>=2.1
   matplotlib>=3.7
   seaborn>=0.12
   jupyterlab>=4.0
   ```
   *(Standard library modules such as `os`, `glob`, `copy`, and `pathlib` are included with Python 3.)*

---

## Dataset Preparation & Running the Notebooks

Raw datasets are not distributed in this repository. Download them directly from their respective public repositories:

1. **DronePropA (Quanser QDrone 2):**
   * Download the 130 `.mat` flight trajectory files containing the `QDrone_data` matrix (filenames prefixed with `F0`–`F3`).
   * The DronePropA notebooks were originally run on **Google Colab** using Google Drive mount + unzip:
     ```python
     from google.colab import drive
     drive.mount('/content/drive')
     # !unzip -q "/content/drive/MyDrive/DronePropA Motion Trajectories Dataset.zip" -d /content/drone_data
     drone_dir = r"/content/drone_data"
     ```
   * **For local or Kaggle runs:** Comment out the `google.colab` and `!unzip` cells and point `drone_dir` to your local directory containing the extracted `.mat` files.

2. **PADRE Parrot Bebop 2 (`Range_data`):**
   * Download the 20 flight `.csv` files from the PADRE Bebop 2 `Range_data` folder (filenames ending with the 4-digit arm fault code, e.g., `..._0000.csv` through `..._1122.csv`).
   * The Bebop 2 notebooks were originally run on **Kaggle**:
     ```python
     drone_dir = r"/kaggle/input/datasets/vyomkeshprakash/range-data"
     ```
   * **For local or Colab runs:** Update `drone_dir` to the path of your local or mounted `Range_data` folder.

3. **Launch Jupyter and execute any experiment notebook:**
   ```bash
   jupyter lab
   ```
   Open the desired notebook under `1 sec variation/` or `2 sec variation/` and run all cells top-to-bottom. Each notebook automatically runs all 25 Nested 5×5 CV folds, prints per-fold single-model and 5-model ensemble metrics, and saves all four evaluation figures.

---

## Generated Artifacts

Each experiment folder contains the executed notebook alongside four high-resolution (300 DPI) diagnostic figures:

* **`*loss curve.png`:** Mean ± std training and validation loss and accuracy curves averaged across all 25 Nested CV runs.
* **`*cm.png`:** Aggregated out-of-fold confusion matrix from the 5-model ensembles across all held-out outer test flights.
* **`*class_report.png`:** Per-class precision, recall, F1-score, and macro/weighted averages heatmap.
* **`*tsne.png`:** 2D t-SNE projection of the fused 512-dimensional embeddings on unseen outer test flights from the lowest-validation-loss checkpoint.

---
