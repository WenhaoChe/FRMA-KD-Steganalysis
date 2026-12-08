# FRMA-KD: Feature-Relation and Margin-Aware Knowledge Distillation for Lightweight LLM Linguistic Steganalysis

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Blog](https://img.shields.io/badge/Research%20Note-wenhaoche.com-2563eb)](https://wenhaoche.com/posts/frma-kd-steganalysis.html)
[![Tech Report](https://img.shields.io/badge/Tech%20Report-PDF-dc2626)](papers/FRMA_KD_TechReport_EN.pdf)

Official code, zero-leakage 8-benchmark datasets, and technical reports for **FRMA-KD** — a two-stage offline knowledge distillation framework that compresses classification-mode Large Language Model (LS-C) linguistic steganalysis detectors from **8B (`Qwen3-8B`)** down to compact **1.7B / 0.6B (`Qwen3-1.7B` / `Qwen3-0.6B`)** students with **zero added inference overhead**.

---

## Key Highlights

- **Solves the Binary Dark-Knowledge Bottleneck**: Binary steganalysis (`cover` vs. `stego`) outputs only 2-D logits, causing vanilla soft-label KD to underperform SFT on complex mixed-algorithm benchmarks. FRMA-KD combines:
  1. **Error-Filtered Margin-Aware Response KD (MA-RKD)** — emphasizes hard boundary samples while blocking misclassified teacher noise;
  2. **Cross-Dimensional Feature Alignment (FA)** — cosine alignment via a training-only linear projector (discarded at inference);
  3. **Intra-Batch Geometric Relation Alignment (RA)** — matches normalized $B \times B$ pairwise cosine Gram matrices between teacher and student.
- **Two-Stage Offline Teacher Caching**: Caches 8B teacher logits & hidden states once (~22 MB per dataset), allowing student distillation without loading the 8B model into VRAM.
- **Strong Results Across 8 Benchmarks & 4 Zero-Shot Cross-Algorithm Transfers**:
  - **Qwen3-1.7B FRMA-KD**: **89.69%** 8-benchmark avg accuracy (**+0.85%** over SFT, **+0.66%** over Vanilla-KD, **+5.38%** over BERT), **4.36× fewer parameters**, **4.21× lower VRAM (3.52 GB)**, **3.02× higher throughput (173.7 samples/s)**, and **+1.94% stronger zero-shot cross-algorithm generalization** over SFT (**+3.50%** on `AC → ADG`).
  - **Qwen3-0.6B FRMA-KD**: **12.42× fewer parameters**, **11.6× lower VRAM (1.28 GB)**, **5.33× higher throughput (307.0 samples/s)**, achieving **75.58 ± 0.31%** (3-seed) on `Algo-Mix` (**+1.50%** over SFT, **+2.50%** over Vanilla-KD, half the variance).

---

## Main Results

### 1. 8-Benchmark Detection Accuracy (%) & Deployment Efficiency (Single NVIDIA A40)

| Method / Model | Params | Peak VRAM | BS=32 Thr. | Movie-AC | News-AC | Twitter-AC | IMDB-AC | IMDB-HC5 | IMDB-ADG | Corpus-Mix | Algo-Mix | **Avg(8) Acc / AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FCN (SPL'19) | — | — | — | 55.00 | 62.00 | 56.25 | 67.75 | 78.50 | 67.50 | 50.75 | 66.25 | 63.00 / 67.59 |
| Zou-BERT (IWDW'21) | 110M | — | — | 94.25 | 95.50 | 84.25 | 76.75 | 84.75 | 77.00 | 90.50 | 71.50 | 84.31 / 91.72 |
| Qwen3-0.6B SFT | 616M | 1.28 GB | 307.0 s/s | 94.25 | 96.25 | 83.25 | **76.75** | **88.50** | **79.75** | 89.50 | 74.50 | **85.34** / **92.58** |
| Qwen3-0.6B Vanilla-KD | 616M | 1.28 GB | 307.0 s/s | **94.75** | **96.50** | 82.75 | 76.00 | 87.50 | 78.50 | **90.00** | 73.50 | 84.94 / **92.58** |
| Qwen3-0.6B FRMA-KD | 616M | **1.28 GB** | **307.0 s/s** | 92.75 | 95.00 | **83.75** | 75.75 | **88.50** | 79.50 | 89.50 | **75.25** | 85.00 / 92.32 |
| Qwen3-1.7B SFT | 1755M | 3.52 GB | 173.7 s/s | 97.00 | **98.00** | 88.75 | 82.50 | 89.50 | 81.50 | 93.25 | **80.25** | 88.84 / 94.81 |
| Qwen3-1.7B Vanilla-KD | 1755M | 3.52 GB | 173.7 s/s | **97.25** | 97.75 | 87.25 | **83.50** | **90.50** | **83.50** | 93.25 | 79.25 | 89.03 / 95.13 |
| **Qwen3-1.7B FRMA-KD** | **1755M** | **3.52 GB** | **173.7 s/s** | **97.25** | 97.50 | **90.00** | **83.50** | **90.50** | 83.25 | **95.25** | **80.25** | **89.69 / 95.52** |
| Qwen3-8B Teacher (LS-C) | 7656M | 14.83 GB | 57.6 s/s | 97.50 | 98.75 | 92.50 | 88.00 | 91.75 | 87.75 | 95.25 | 87.50 | 92.38 / 97.45 |

### 2. Zero-Shot Cross-Algorithm Generalization (Unseen Steganography)

| Model / Method | AC → ADG | HC5 → ADG | ADG → AC | ADG → HC5 | **Avg Acc (%)** | **Avg AUC (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B SFT | 81.25 | 64.50 | 82.50 | 76.00 | 76.06 | 86.47 |
| Qwen3-1.7B Vanilla-KD | 82.75 | 64.25 | 82.75 | **76.50** | 76.56 | 85.98 |
| **Qwen3-1.7B FRMA-KD (Ours)** | **84.75** | **67.00** | **84.00** | 76.25 | **78.00 (+1.94)** | **87.54 (+1.56)** |
| Qwen3-8B Teacher (LS-C) | 88.50 | 78.00 | 87.25 | 84.75 | 84.62 | 93.38 |

<p align="center">
  <img src="outputs/figures/pareto_efficiency.png" width="48%" />
  <img src="outputs/figures/tsne_algo_mix.png" width="48%" />
</p>

---

## Repository Structure

```text
FRMA-KD-Steganalysis/
├── configs/default.json          # Model & training hyperparameters
├── data/                         # 8 verified zero-leakage benchmark splits (train/val/test CSV + manifest)
├── src/
│   ├── models.py                 # Single-pass LS-C LoRA wrapper + train-only projector
│   ├── losses.py                 # CE, Vanilla-KD, MA-RKD, FA, RA, FRMA-KD
│   ├── dataset.py                # Dataset & offline teacher cache loader
│   └── metrics.py                # Acc, F1, Precision, Recall, ROC-AUC
├── scripts/
│   ├── prepare_datasets.py       # Zero-leakage benchmark construction & SHA256 verification
│   ├── train_teacher.py          # Stage 1: Train 8B LS-C teacher & export offline cache
│   ├── train_student.py          # Stage 2: Distill 0.6B / 1.7B student from offline cache
│   ├── train_baselines.py        # FCN & Zou-BERT baselines
│   ├── eval_cross_algo.py        # Zero-shot cross-algorithm evaluation
│   ├── export_ta_cache.py        # Teaching-assistant (8B -> 1.7B -> 0.6B) cache export
│   ├── benchmark_speed.py        # A40 VRAM / latency / throughput benchmark
│   └── build_paper_assets.py     # Automated tables & figures
├── outputs/                      # Figures, speed_benchmark.json, cross_algo_results.json
└── papers/                       # English 5-page Tech Report PDF & Chinese Full Paper PDF
```

---

## Quick Start

```bash
# 1. Install dependencies (Python >= 3.10, PyTorch >= 2.4, transformers >= 4.51)
pip install -e .

# 2. Smoke test on provably secure IMDB-ADG (single A40/A100 GPU)
bash run_a40.sh smoke 0

# 3. Full 8-benchmark matrix, ablations, and speed benchmark
bash run_a40.sh main 0
bash run_a40.sh ablation 0
bash run_a40.sh benchmark 0
```

## Author & Citation

- **Wenhao Che** (School of Future Technology, Beijing University of Posts and Telecommunications)
- Homepage & Research Note: [wenhaoche.com](https://wenhaoche.com)
- Email: `chewenhao@bupt.edu.cn`

If you find this code or benchmark split useful, please cite the original foundational datasets (VAE-Stega, ADG, GS-Llama) and reference this repository.
