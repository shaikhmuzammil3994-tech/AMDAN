# AMDAN: Adaptive Multi-Scale Dynamical Anomaly Detection Network

[![Python 3.10+](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![License: MIT](https://shields.io)](LICENSE)

**AMDAN** is a **16.51M-parameter** deep learning framework for system log anomaly detection that combines **semantic log template encoding**, **multi-scale Transformer representations**, **GraphSAGE structural context (`GraphContextModule`)**, **continuous-time Neural ODE dynamics**, and **epistemic ensemble uncertainty estimation**.

---

## HDFS Benchmark Results (`best_model_epoch4.pt`)

### 1. Session / Block-Level Performance (`283` Test Blocks)

| Checkpoint | Scoring Method | Optimal Threshold | Precision | Recall | F1 Score | PR-AUC | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Epoch 1 | `final_score` | 0.05 | 91.13% | **98.93%** | 0.9487 | 0.9906 | 0.9813 |
| Epoch 2 | `final_score` | 0.55 | **94.06%** | 81.98% | 0.8760 | 0.8850 | 0.9765 |
| Epoch 3 | `softmax_prob` | 0.05 | 92.04% | **98.93%** | **0.9536** | **0.9916** | **0.9837** |
| **Epoch 4 (Final)** | `softmax_prob` | **0.15** | 92.00% | 98.40% | **0.9509** | **0.9908** | **0.9820** |
| **Epoch 4 (Final)** | `final_score` | **0.40** | 92.00% | 98.40% | **0.9509** | 0.9872 | 0.9794 |

### 2. Sliding-Window Performance (`115,013` Windows, 1,000-Sample Bootstrap 95% CI)

| Metric | Score | 95% Confidence Interval / Notes |
| :--- | :---: | :--- |
| **Precision** | **94.06%** | `5,335` True Positives / `337` False Positives |
| **Recall** | **81.98%** | Across `6,508` anomalous windows |
| **Normal Specificity** | **99.69%** | `0.31%` False Positive Rate across `108,505` normal windows |
| **Window F1 Score** | **0.8760** | Evaluated at default `0.50` threshold |
| **Window ROC-AUC** | **0.8675** | `[0.8601, 0.8753]` |
| **Window PR-AUC** | **0.7974** | `[0.7881, 0.8070]` (vs. `0.057` random baseline) |
| **Calibration (NLL / ECE)** | `0.8714` / `0.3459` | Pre-temperature-scaling reliability metrics |

### 3. Systems & Hardware Efficiency (NVIDIA T4 GPU)
- **Model Parameters:** `16,513,997` (`16.51M`)
- **Inference Throughput:** `200.46 samples/sec`
- **Mean Batch Latency:** `1,277.05 ms` (`p95`: `1,343.25 ms`)
- **Peak GPU VRAM:** `11.86 GB` (`11,859.90 MB`)

---

## Visual Diagnostics

| ROC & Precision-Recall Curves | Confusion Matrix & Calibration |
| :---: | :---: |
| ![ROC Curve](results/amdan_hdfs_full_gpu/eval_epoch4_gpu/figures/roc_curve.png) | ![Confusion Matrix](results/amdan_hdfs_full_gpu/eval_epoch4_gpu/figures/confusion_matrix.png) |
| ![PR Curve](results/amdan_hdfs_full_gpu/eval_epoch4_gpu/figures/pr_curve.png) | ![Calibration Plot](results/amdan_hdfs_full_gpu/eval_epoch4_gpu/figures/calibration.png) |

---

## Quickstart

```bash
pip install torch torch_geometric torchdiffeq drain3 scikit-learn pyyaml matplotlib seaborn tqdm
python amdan_single_fast.py --config amdan_hdfs_fast.yaml
python run_eval.py
```
