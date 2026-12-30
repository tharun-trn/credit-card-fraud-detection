# 🛡️ Credit Card Fraud Detection System

An end-to-end machine learning pipeline and interactive **Streamlit** web application for detecting fraudulent credit card transactions on a highly imbalanced dataset (~0.17% fraud rate). 

Built with a focus on **data-leakage prevention**, **proper evaluation metrics for imbalanced classification**, **validation-based threshold tuning**, and **SHAP explainability**.

---

## 📌 Project Overview

In real-world financial datasets, accuracy is misleading (the *"accuracy paradox"*): a model that blindly predicts "Legitimate" for every transaction still achieves **99.83% accuracy** while catching **zero** fraud.

This project solves that by:
1. Using a **stratified 70/15/15 Train / Validation / Test split** (`random_state=42`) to preserve the ~0.17% fraud ratio across all sets.
2. Fitting **`StandarScaler`** *strictly* on the training set to prevent data leakage.
3. Evaluating models using **Precision, Recall, F1-Score, and PR-AUC** rather than raw accuracy.
4. Tuning the **decision probability threshold** on the validation set (`0.9675`) before running a single final evaluation on the holdout test set.
5. Integrating **SHAP (TreeExplainer)** for global and local model explainability.
6. Deploying the trained pipeline as an interactive **Streamlit** web app.

---

## 📊 Model Progression & Results

| Model Stage | Precision | Recall | F1-Score | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression (undersampled)** | 4.16% | 90.00% | 0.080 | Severe false alarms (~96/100 flags wrong) |
| **Logistic Regression (default)** | 89.29% | 55.56% | 0.685 | Too conservative; missed ~44% of frauds |
| **Random Forest (default `0.5` threshold)** | 60.33% | 81.11% | 0.692 | Caught more fraud, but high false alarms |
| **XGBoost (val-tuned threshold `0.9675`)** | **80.60%** | **76.06%** | **0.783** | **Best overall balance (PR-AUC: `0.709`)** |

### Final Holdout Test Set Performance (`XGBoost`, `42,559` transactions)
* **Test PR-AUC:** `0.7087`
* **Accuracy:** `99.93%`
* **Precision (Fraud):** `80.60%`
* **Recall (Fraud):** `76.06%`
* **F1-Score (Fraud):** `0.7826`
* **Full Dataset Streamlit Scan:** `284,807` transactions scanned → `472` flagged as fraud (`0.166%`, closely matching the actual `0.17%` fraud rate).

---

## 🔍 Explainability (SHAP)

To move beyond a "black-box" prediction, this project uses **SHAP (`TreeExplainer`)** to explain:
* **Global Feature Importance:** Summary plots showing which anonymized PCA features (`V1`–`V28`), `Time`, and `Amount` drive fraud predictions overall.
* **Local Explanations:** Waterfall plots explaining *why* a specific flagged transaction received a high fraud probability.

---

## 🛠️ Tech Stack

* **Language:** Python 3.12
* **ML & Data:** XGBoost, Scikit-Learn, Pandas, NumPy, Joblib
* **Explainability:** SHAP
* **Web App:** Streamlit

---

## 📂 Project Structure

```text
credit-card-fraud-detection/
├── app.py                   # Streamlit web application
├── fraud_pipeline.joblib    # Saved XGBoost model + StandarScaler + threshold
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation