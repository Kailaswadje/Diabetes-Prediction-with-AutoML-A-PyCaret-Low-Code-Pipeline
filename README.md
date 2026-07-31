# 🩸 Diabetes Prediction with AutoML — A PyCaret Low-Code Pipeline

Predicting diabetes from clinical measurements using **PyCaret**, the low-code AutoML library — training, comparing, tuning, and evaluating a dozen models in a fraction of the code a manual scikit-learn workflow would need.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![PyCaret](https://img.shields.io/badge/PyCaret-AutoML-yellow)
![Healthcare](https://img.shields.io/badge/Domain-Healthcare%20ML-red)
![LowCode](https://img.shields.io/badge/Approach-Low--Code-9cf)

---

## 📌 The Idea

Building a solid classification baseline usually means writing the same boilerplate: split, scale, encode, train five models, cross-validate, tune, evaluate. **AutoML compresses that cycle.** This project uses PyCaret to answer a clinically important question — *can we predict diabetes from routine measurements?* — while demonstrating what low-code tooling does well and where human judgement is still essential.

---

## 📊 Dataset

The classic **Pima Indians Diabetes** dataset — 768 female patients with:

| Feature | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-hour serum insulin |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Genetic diabetes likelihood score |
| `Age` | Age in years |
| **`Outcome`** | Diabetes diagnosis (1) or not (0) |

⚠️ Data quirk handled: several columns use **0 to mean "missing"** (a BMI of 0 is biologically impossible) — these are treated as missing values, not real zeros.

---

## 🔬 The PyCaret Workflow

```
setup() ──► compare_models() ──► create_model() ──► tune_model()
        ──► evaluate_model() ──► predict_model() ──► finalize & save
```

### 1️⃣ `setup()`
One call configures the entire experiment — train/test split, imputation, scaling, and encoding — with a printed audit of every preprocessing decision.

### 2️⃣ `compare_models()`
Trains and cross-validates **all available classifiers** (Logistic Regression, Random Forest, Gradient Boosting, LightGBM, KNN, Naive Bayes, and more), ranked by chosen metric in a single leaderboard.

### 3️⃣ `tune_model()`
Automated hyperparameter search over the best candidate.

### 4️⃣ Evaluation
Confusion matrix, ROC curve, precision-recall curve, feature importance, and learning curves — all one-liners.

---

## 📈 Results

| Stage | Model | Accuracy | AUC | Recall |
|---|---|---|---|---|
| Best baseline | XXXX | XX% | X.XX | XX% |
| After tuning | XXXX | XX% | X.XX | XX% |

> In a medical screening context, **recall on the diabetic class** deserves priority — missing a true diabetic (false negative) is costlier than a false alarm that leads to a confirmatory test.

---

## 💡 Key Takeaways

- **AutoML excels at breadth** — a full model leaderboard in minutes surfaces candidates you might not have tried
- **Glucose and BMI dominate** feature importance, aligning with clinical knowledge — a sanity check that the model learns medicine, not noise
- **Low-code ≠ no-thought** — the 0-as-missing trap, metric choice, and class imbalance all required human decisions PyCaret can't make for you
- AutoML is a **baseline accelerator**, not a replacement for understanding the pipeline underneath

---

## 🧰 Tech Stack

- **Python 3**
- **PyCaret** — AutoML classification module
- **Pandas / NumPy** — data preparation
- **Matplotlib / Seaborn** — supplementary EDA
- **Jupyter Notebook**

---

## 📂 Repository Structure

```
├── notebook.ipynb        # PyCaret AutoML pipeline
├── README.md             # This documentation
└── data/                 # Pima diabetes dataset (or loading instructions)
```

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/Kailaswadje/Diabetes-Prediction-with-AutoML-A-PyCaret-Low-Code-Pipeline.git
cd Diabetes-Prediction-with-AutoML-A-PyCaret-Low-Code-Pipeline

# Install dependencies (PyCaret pins its own dependencies — a fresh venv is recommended)
pip install pycaret pandas jupyter

# Launch
jupyter notebook
```

---

## 🔮 Possible Extensions

- [ ] Deploy the finalised model as a Streamlit prediction app
- [ ] Add SHAP explainability on top of the tuned model
- [ ] Compare PyCaret's best against a hand-tuned scikit-learn pipeline
- [ ] Calibrate predicted probabilities for clinical interpretability

---

## 👤 Author

**Kailas Wadje**
MSc Data Science & AI, University of Liverpool

- GitHub: [@Kailaswadje](https://github.com/Kailaswadje)
- LinkedIn: [linkedin.com/in/kwadaje](https://www.linkedin.com/in/kwadaje/)

---

⭐ If this showed you what AutoML can (and can't) do, give it a star!
