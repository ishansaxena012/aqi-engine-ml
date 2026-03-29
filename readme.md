# AQI Prediction Engine 🌍

### "Turns out, ML is more than just if-else statements."

A production-ready Machine Learning pipeline built during the **We360.ai Hackathon**, designed to transform raw backend data into actionable AQI predictions across Indian cities.

---

## Quick Start

Reproducible, minimal, and backend-friendly. No notebooks required.

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Inference

```bash
python3 inference.py --input test.csv --output predictions.csv
```

---

## Overview

* **Model:** Random Forest Classifier (preferred for robustness and interpretability over XGBoost)
* **Features:**

  * Temporal lags (e.g., previous day PM2.5)
  * 7-day rolling averages
  * Seasonal indicators
* **Performance:** **0.77 Weighted F1-score** on validation data

---

## Tech Stack

`Python` · `Scikit-learn` · `Pandas` · `Joblib`

---

* Designed with a backend-first mindset: clean pipelines, reproducible inference
* Optimized for structured tabular data rather than experimental workflows

---

## Acknowledgements

Built during the **VIT-B Hackathon** in collaboration with the **We360.ai team**.
