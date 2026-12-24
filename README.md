# GPU-Accelerated Unsupervised Anomaly Detection (CPU vs. NVIDIA T4)

A comparative benchmark of three unsupervised anomaly detection paradigms—**Local Outlier Factor (LOF)**, **One-Class SVM (RBF)**, and **Elliptic Envelope (MCD)**—on multi-modal 8D network telemetry, paired with a **CPU (`scikit-learn`) vs. NVIDIA T4 GPU (`RAPIDS cuML`)** scaling study on the core k-NN distance bottleneck.

## Key Results

- **100% Attack Recall:** All three models detected `400/400` unseen attacks (DDoS bursts, port scans, and stealthy data exfiltration) with zero labeled anomalies in training.
- **Up to 24.01× GPU Speedup:** Offloading exact k-NN density search (`k = 25`) from CPU to an NVIDIA Tesla T4 reduced `50,000`-flow execution time from `4,980.74 ms` to `248.52 ms`.
- **Latency vs. Accuracy Trade-offs:** With near-identical detection performance (`F1 ≈ 0.82`, `ROC-AUC ≈ 1.00`), compute profile becomes the main deployment differentiator—Elliptic Envelope scored `1,600` test flows in `1.09 ms` but took `1,215.66 ms` to fit.

---

## Experimental Setup

- **Dataset:** Synthetic 8-feature network telemetry (`4,400` flows, `float32`, `seed = 42`) consisting of 2 normal traffic modes (Web `65%`, Streaming/API `35%`) and 3 unseen attack profiles (DDoS, Port Scan, Data Exfiltration).
- **Zero-Leakage Split:** Normal indices are shuffled before splitting (`2,800` normal-only flows for training; `1,200` normal + `400` attacks for testing).
- **Preprocessing:** `RobustScaler` (median/IQR scaling) fitted strictly on `X_train` to prevent feature magnitude dominance and data leakage.
- **Environment:** Google Colab — CPU (`scikit-learn 1.6.1`, `n_jobs=-1`) vs. NVIDIA Tesla T4 (`15 GB VRAM`, `RAPIDS cuML 26.06.00`).

> **Engineering Note:** Before shuffling `norm_idx`, normal Streaming/API traffic leaked disproportionately into the test split, causing One-Class SVM and Elliptic Envelope to flag 100% of normal test traffic as anomalous. Shuffling the multi-modal baseline resolved the distribution shift.

---

## Model Comparison (1,600 Test Flows, `contamination / nu = 0.15`)

| Algorithm | Precision | Recall | F1-Score | ROC-AUC | Fit (ms) | Infer (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Local Outlier Factor (LOF)** | 0.6957 | 1.000 | 0.8205 | 1.0000 | 65.21	36.60 | 36.60  |
| **One-Class SVM (RBF)** | 0.6908 | 1.000 | 0.8172 | 0.9998 | 70.20 | 31.13 |
| **Elliptic Envelope (MCD)** | 0.7018 | 1.000 | 0.8247 | 0.9998 | 1215.66 | 1.09 |

### 2D PCA Decision Boundaries
![2D PCA Decision Boundaries](charts/3_pca_boundaries.png)

---

## CPU vs. NVIDIA T4 GPU Scaling Benchmark (`k = 25`, 8D `float32`)

Exact k-NN distance search benchmarked after CUDA context warm-up:

| Dataset Size ($n$) | CPU — `scikit-learn` (ms) | GPU — NVIDIA T4 `cuML` (ms) | GPU Speedup |
| :---: | :---: | :---: | :---: |
| 2,000 | 57.59 | 3.47 | **16.62×** |
| 5,000 | 172.19 | 7.78 | **22.12×** |
| 10,000 | 410.51 | 17.10 | **24.01×** |
| 25,000 | 1,626.92 | 70.13 | **23.20×** |
| 50,000 | 4,980.74 | 248.52 | **20.04×** |

![CPU vs NVIDIA T4 GPU Scaling](charts/4_cpu_vs_gpu_scaling.png)

---

## Running the Notebook

1. Open `gpu_anomaly_detection_benchmark.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Set hardware accelerator: **Runtime → Change runtime type → T4 GPU**.
3. Run all cells top-to-bottom (`cuML` is preinstalled on Colab GPU runtimes).
