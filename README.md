# Surface Defect & Visual Anomaly Detector

A hybrid **Computer Vision & Deep Learning** visual inspection pipeline that detects surface defects (scratches, dents/spots, and color/rust anomalies) on manufactured metallic surfaces. It combines classical **OpenCV** image processing for defect localization with a pre-trained **PyTorch ResNet18** feature extractor for unsupervised anomaly scoring.

---

## Architecture

The pipeline runs in two complementary stages:

1. **Classical Defect Localization (`opencv_detector.py`)**
   - Converts the input image to **grayscale** and applies **Gaussian Blur** (`5x5`) to suppress brushed-metal grain and sensor noise.
   - Runs **Canny Edge Detection** (`50, 150`) followed by **morphological dilation** to connect fragmented edges.
   - Extracts **external contours**, filters out noise below `80 px`, draws **red bounding boxes**, computes **defect area %**, and outputs `PASS` / `FAIL` before-and-after comparisons.

2. **Deep Learning Anomaly Scoring (`dl_anomaly_scorer.py`)**
   - Loads a pre-trained **ResNet18** (`IMAGENET1K_V1`) model with its final classification head replaced by `nn.Identity()` to extract **512-dimensional feature embeddings**.
   - Compares each test surface against a normal reference image (`data/good/good_1.png`) using **Cosine Similarity**.
   - Computes an **Anomaly Score (`1 - Cosine Similarity`)**—requiring **zero model training** on defect labels.

---

## Results

| Metric | Good Surfaces (`good_1`–`good_5`) | Defective Surfaces (`defect_1`–`defect_5`) |
| :--- | :---: | :---: |
| **OpenCV Status** | 5 / 5 `PASS` (`0.00%` area) | 5 / 5 `FAIL` (`1.04%`–`4.12%` area) |
| **ResNet18 Anomaly Score** | `0.0108` – `0.0273` | `0.2483` – `0.3703` |

### Sample Outputs

- **OpenCV Defect Localization (Before vs. After):**

  ![OpenCV Defect Detection](outputs/opencv_defect_3.png)

- **OpenCV Clean Surface Check (`PASS`):**

  ![OpenCV Good Surface](outputs/opencv_good_1.png)

- **ResNet18 Anomaly Score Comparison:**

  ![ResNet18 Anomaly Scores](outputs/dl_anomaly_scores.png)
---

## Project Structure

```text
surface-defect-detector/
├── data/
│   ├── good/                  # Normal reference surface images
│   └── defective/             # Surface images with scratches, spots, and rust
├── outputs/                   # Saved before/after comparisons & score charts
├── generate_data.py           # Synthetic brushed-metal dataset generator
├── opencv_detector.py         # Classical OpenCV defect localization script
├── dl_anomaly_scorer.py       # PyTorch ResNet18 cosine-similarity scorer
├── requirements.txt           # Project dependencies
└── README.md
