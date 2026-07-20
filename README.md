# Diabetes Prediction with AutoML — PyCaret Low-Code Pipeline

An end-to-end **AutoML classification workflow** using PyCaret 3.3.2 on the Pima Indians Diabetes dataset (**768 patients × 9 clinical features**) — benchmarking **15 algorithms in a single command**, then tuning, evaluating, and exporting a deployable model pipeline.

## Objective

Manual model selection is slow: import, fit, score, repeat, fifteen times. This project demonstrates the low-code alternative — PyCaret's `setup() → compare_models() → tune_model() → predict_model() → save_model()` workflow — while showing that AutoML doesn't remove the need for judgement: domain-aware cleaning and honest metric reading still decide whether the result is any good.

## Dataset

| Property | Detail |
|---|---|
| Records | 768 patients × 9 columns (Pima Indians Diabetes) |
| Target | `Outcome` — 268 diabetic (34.9%) / 500 non-diabetic |
| Features | Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age |
| Data quality | No nulls or duplicates — but **biologically impossible zeros** hiding as valid values |

## Domain-Aware Cleaning (the step AutoML can't do for you)

Glucose, blood pressure, skin thickness, insulin, and BMI cannot be zero in a living patient — those zeros are disguised missing values. Each was replaced with its column median, visibly shifting the distributions: mean Glucose 120.9 → 121.7, BloodPressure 69.1 → 72.4, and Insulin 79.8 → 94.7. Skipping this step would have fed every model corrupted signal.

## Workflow

1. **Cleaning** — median replacement of impossible zeros
2. **Holdout carve-out** — 80/20 sample (614 train / 154 unseen), so final predictions face truly unseen data
3. **`setup()`** — target `Outcome`, `session_id=123` for reproducibility; PyCaret's internal 429/185 split with **10-fold StratifiedKFold**
4. **`compare_models()`** — 15 algorithms benchmarked on 7 metrics automatically
5. **`create_model('ridge')` + `tune_model()`** — hyperparameter search (result: defaults were already optimal — tuning changed nothing, itself a finding)
6. **`predict_model()` + `save_model()`** — holdout evaluation and export of the full preprocessing + model pipeline

## Leaderboard Highlights (10-fold CV)

| Model | Accuracy | AUC | Train Time |
|---|---|---|---|
| **Ridge Classifier** | **0.7601** | 0.8187 | **0.022s** |
| Linear Discriminant Analysis | 0.7578 | 0.8191 | 0.021s |
| Logistic Regression | 0.7554 | 0.8174 | 0.808s |
| Extra Trees | 0.7458 | 0.8141 | 0.150s |
| Random Forest | 0.7249 | 0.7926 | 0.191s |
| XGBoost | 0.7039 | 0.7497 | 0.112s |
| LightGBM | 0.6992 | 0.7610 | 0.076s |
| Dummy baseline | 0.6574 | 0.500 | — |

**The headline: three simple linear models beat XGBoost and LightGBM** on this small tabular dataset — and Ridge trains ~37× faster than Logistic Regression for essentially identical accuracy. Gradient boosting is not a default answer.

## Holdout Performance (154 unseen patients)

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| **0.800** | 0.776 | 0.594 | 0.673 |

Honest read: 80% accuracy comfortably beats the 65.7% dummy baseline, but **recall of 0.59 means ~4 in 10 diabetic patients go undetected** — for a medical screening tool, the next iteration should trade precision for recall via threshold tuning or class weighting.

## Tech Stack

`Python` · `PyCaret 3.3.2` · `pandas` · `NumPy` · Google Colab

## Repository Structure

```
├── Diabetes_PyCaret_AutoML.ipynb   # Full AutoML workflow notebook
├── diabetes.csv                    # Pima Indians dataset (768 patients)
├── final_ridge_model.pkl           # Saved pipeline (preprocessing + model)
└── README.md
```

## How to Run

```bash
pip install pycaret==3.3.2
jupyter notebook Diabetes_PyCaret_AutoML.ipynb
```

---

*Author: Kailas Wadje — MSc Data Science & AI, University of Liverpool*
