# HealthScope — Healthcare Analytics & Prediction

An end-to-end, portfolio-ready healthcare analytics app. HealthScope cleans a public
diabetes dataset, explores it interactively, trains and compares two classifiers, and
exposes a patient risk calculator with probability scores — built with **Python,
Streamlit, Pandas, Plotly and Scikit-learn**.

![Python](https://img.shields.io/badge/Python-3.10%2B-0F766E?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49%2B-0F766E?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-0F766E?style=flat-square)

---

## Overview

HealthScope is a single Streamlit application organised into five pages:

| Page | What it does |
| --- | --- |
| **Overview** | Cohort KPIs, class balance, glucose distribution and key insights |
| **Data explorer** | Distributions, correlation matrix, risk-factor bands and a data-quality report |
| **Model performance** | Test-set and cross-validated metrics, confusion matrices, ROC curves and feature importance |
| **Prediction** | Interactive form that returns a probability score, a risk band and an explanation |
| **About** | Methodology, leakage prevention, limitations and the medical disclaimer |

The design goal is a calm, clinical interface — a single teal accent, slate neutrals and
no decoration — rather than a generic dashboard template. Pages are deep-linkable, e.g.
`http://localhost:8501/?page=Prediction`.

---

## Screenshots

| Overview | Data explorer |
| --- | --- |
| ![Overview](docs/overview.png) | ![Data explorer](docs/data-explorer.png) |

| Model performance | Prediction |
| --- | --- |
| ![Model performance](docs/model-performance.png) | ![Prediction](docs/prediction.png) |

---

## Dataset

**Pima Indians Diabetes Database** (UCI Machine Learning Repository / NIDDK): 768 patient
records with 8 clinical features and a binary outcome (35% positive).

The data is bundled at `data/diabetes.csv` so the project runs fully offline. If that file
is missing, the loader fetches it from a public mirror and caches it; if there is no
network, it falls back to a deterministic synthetic sample with the same schema.

| Feature | Description |
| --- | --- |
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose (2-hour OGTT, mg/dL) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-hour serum insulin (µU/mL) |
| `BMI` | Body mass index (kg/m²) |
| `DiabetesPedigreeFunction` | Family-history score |
| `Age` | Age (years) |

---

## Results

Metrics are reported from **5-fold stratified cross-validation** (stable, less sensitive to
the single test split); test-set scores for a 20% hold-out are shown for the two headline
metrics.

| Metric | Logistic Regression | Random Forest |
| --- | ---: | ---: |
| Accuracy | **0.772** | 0.764 |
| Precision | **0.726** | 0.701 |
| Recall | 0.571 | 0.571 |
| F1-score | **0.636** | 0.627 |
| ROC-AUC | 0.837 | **0.840** |
| Balanced accuracy | **0.726** | 0.719 |

Single 20% hold-out test set: **ROC-AUC 0.813 (logistic regression)** and **0.806 (random
forest)**; accuracy 0.708 and 0.747 respectively. Because the classes are imbalanced,
**recall and F1 are read alongside accuracy**.

**Most influential features** (consistent across both models): `Glucose` by a wide margin,
then `BMI`, `Age`, `DiabetesPedigreeFunction` and `Insulin` — matching clinical expectation.

---

## Data cleaning & leakage prevention

* **Domain cleaning.** A recorded value of `0` for glucose, blood pressure, skin thickness,
  insulin or BMI is physiologically impossible and is treated as **missing**. Duplicate rows
  are dropped.
* **Statistical preprocessing is fit on training data only.** Median imputation and
  standardisation live inside an sklearn `Pipeline`, so their statistics come from the
  training fold and are reused on test data — never the reverse.
* **Cross-validation refits the whole pipeline** on each fold.
* **No target-derived features** are used.

These choices are the difference between an honest model and one that only looks good.

---

## Project structure

```
healthscope/
├── app.py                    # Streamlit entry point (navigation + data/model loading)
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── .streamlit/
│   └── config.toml           # theme
├── docs/                     # screenshots used in this README
├── assets/
│   └── styles.css            # minimal custom CSS
├── data/
│   └── diabetes.csv          # bundled dataset (768 rows)
├── scripts/
│   └── smoke_test.py         # headless test that renders every page
└── src/
    ├── config.py             # schema, labels, units, disclaimer copy
    ├── theme.py              # palette + Plotly styling helpers
    ├── data_loader.py        # local → remote → synthetic loading
    ├── preprocessing.py      # domain cleaning + leak-free pipelines
    ├── eda.py                # exploratory figures
    ├── modeling.py           # training, cross-validation, evaluation
    ├── insights.py           # derived statistics + written insights
    ├── ui.py                 # small Streamlit building blocks
    └── views/
        ├── overview.py
        ├── explorer.py
        ├── performance.py
        ├── predict.py
        └── about.py
```

---

## Getting started

Requires **Python 3.10+**.

```bash
git clone <your-repo-url>
cd healthscope

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

### Optional: run the smoke test

Renders every page (and submits the prediction form) headlessly, failing on any exception:

```bash
python scripts/smoke_test.py
```

---

## Notes on the models

* **Logistic Regression** — an interpretable linear baseline. Coefficients are signed, so
  the app shows which measurements push a prediction toward diabetes and which push away.
* **Random Forest** — captures non-linear interactions and provides impurity-based feature
  importances.
* Hyperparameters (test size, regularisation, tree count/depth, class weighting) are
  adjustable live from the sidebar on the **Model performance** page; the models retrain on
  change.

### Evaluation metrics

* **Accuracy** — share of all predictions that are correct.
* **Precision** — of the patients flagged as diabetic, the share who truly are.
* **Recall** — of the patients who truly are diabetic, the share the model finds.
* **F1-score** — harmonic mean of precision and recall.
* **ROC-AUC** — threshold-independent ranking quality.
* **Balanced accuracy** — average recall across both classes; robust to class imbalance.

Because the cohort is imbalanced, accuracy alone can be misleading, so recall and F1 are
read alongside it.

---

## Tech stack

`Python` · `Streamlit` · `Pandas` · `NumPy` · `Scikit-learn` · `Plotly`

---

## Medical disclaimer

HealthScope is an **educational portfolio project**. Its models are trained on a small
historical research dataset and must **not** be used for clinical decision-making,
diagnosis or treatment. Predictions are statistical estimates, not medical advice. Always
consult a qualified healthcare professional about your health.

---

## License

Released under the [MIT License](LICENSE).
