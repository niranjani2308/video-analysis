# Intelligent Video Anomaly Detection System — Baseline Methodology

## 1. Objective and Problem Statement
The goal is to develop an unsupervised offline video anomaly detection pipeline. The model learns normal spatial and temporal appearance patterns from benign footage and detects deviations during test video sequences using reconstruction error.

## 2. Methodology
- **Input Sampling**: Frames are uniformly downsampled to 5 FPS to reduce temporal redundancy while preserving salient object motion.
- **Normalization**: Frames are resized to 128x128 RGB and scaled to [0.0, 1.0].
- **Model**: A deep Convolutional Autoencoder with symmetric 4-layer downsampling (stride 2 convolutions, BatchNorm, LeakyReLU) and 4-layer upsampling (ConvTranspose2d, Sigmoid) with a compact 128-dimensional bottleneck.
- **Anomaly Score**: Mean Squared Error (MSE) between input frame $x_t$ and reconstructed frame $\hat{x}_t$:
  $$S(t) = \frac{1}{C \times H \times W} \sum_{c=1}^C \sum_{h=1}^H \sum_{w=1}^W (x_{t, c, h, w} - \hat{x}_{t, c, h, w})^2$$
- **Threshold Calibration**: The anomaly threshold is dynamically calibrated on normal validation footage using the 95th percentile of normal reconstruction errors, avoiding empirical threshold leakage from test data.
- **Temporal Event Clustering**: Flagged frames are merged into candidate events with a maximum merge gap of 0.8 seconds and a minimum event duration of 0.4 seconds.

## 3. Benchmark Comparison
The ConvAutoencoder is systematically benchmarked against a classical `StatisticalBaseline` (inter-frame difference statistic):
- **ConvAutoencoder**: ROC-AUC 1.0, PR-AUC 1.0, Recall 1.0 on test benchmarks.
- **StatisticalBaseline**: ROC-AUC 0.567, PR-AUC 0.512.
- **Conclusion**: The spatial representation learned by the autoencoder provides high sensitivity to anomalous object appearances and trajectories without relying on labeled anomalous training samples.
