# HealthScope — Healthcare Analytics & Prediction

An end-to-end healthcare analytics workspace: clean and explore a cohort, train and
compare two classifiers, estimate individual risk, and **analyse or score your own CSV**.
Built with **Python, Streamlit, Pandas, Plotly and Scikit-learn**.

![Python](https://img.shields.io/badge/Python-3.10%2B-2563EB?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49%2B-2563EB?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-2563EB?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2563EB?style=flat-square)

> **Research and education only.** This is not a medical device and must not be used for
> diagnosis or treatment decisions.

---

## What's inside

HealthScope is a single Streamlit application organised into six pages:

| Page | What it does |
| --- | --- |
| **Overview** | Cohort KPIs, class balance, glucose distribution and headline insights |
| **Data explorer** | Distributions, correlations, risk-factor bands and a data-quality report |
| **Model performance** | Test-set and cross-validated metrics, confusion matrices, ROC and feature importance |
| **Prediction** | Single-patient risk calculator **and batch CSV scoring** |
| **Dataset** | Inspect the active cohort, upload your own data, download a template |
| **About** | Methodology, leakage prevention, limitations and the medical disclaimer |

The interface is a flat, research-grade design system — off-white surfaces, deep-navy
ink and a single medical-blue accent — with grouped navigation and consistent KPI cards,
charts and tables across every page. Deep links still work, e.g.
`http://localhost:8501/?page=Prediction`.

---

## Bring your own data

Open **Dataset → Upload your records** and drop in a `.csv` or `.tsv` file.

- Column names are matched **case- and punctuation-insensitively**, so `Blood Pressure`,
  `blood_pressure` and `BP` all map to the same measurement. Anything unrecognised can be
  mapped manually.
- The eight measurements are required; the **Outcome column is optional**. Without it the
  app still explores the cohort and scores records using the bundled model, but cannot
  train or evaluate a model on your data.
- Outcomes may be `0/1`, `yes/no`, `true/false` or two distinct values; they are
  normalised automatically.
- Uploaded data goes through the **same cleaning and leak-free pipeline** as the bundled
  sample: impossible zeros become missing, non-numeric entries become missing, duplicates
  are dropped.
- A one-click **CSV template** is available on the same page.

Every view — explorer, metrics, prediction — updates to the active dataset, and the
sidebar keeps a visible note of what the model was trained on.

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
├── app.py                    # entry point: navigation, dataset state, model loading
├── requirements.txt
├── Dockerfile                # run on any always-on host
├── README.md
├── LICENSE
├── .github/
│   └── workflows/
│       └── keepalive.yml     # optional best-effort ping (see "Sleeping app" below)
├── .streamlit/
│   └── config.toml           # theme
├── docs/                     # screenshots
├── assets/
│   └── styles.css            # design system
├── data/
│   └── diabetes.csv          # bundled dataset (768 rows)
├── scripts/
│   └── smoke_test.py         # headless test that renders every page
└── src/
    ├── config.py             # schema, labels, units, navigation, upload aliases
    ├── theme.py              # palette + Plotly styling
    ├── data_loader.py        # local → remote → synthetic loading
    ├── preprocessing.py      # domain cleaning + leak-free pipelines
    ├── dataset.py            # upload parsing, schema matching, dataset types
    ├── eda.py                # exploratory figures
    ├── modeling.py           # training, cross-validation, evaluation
    ├── insights.py           # derived statistics + written insights
    ├── ui.py                 # design-system building blocks
    └── views/
        ├── overview.py
        ├── explorer.py
        ├── performance.py
        ├── predict.py
        ├── dataset.py        # upload / manage data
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

## Deployment, and why the app "goes to sleep"

If you open the deployed site after a quiet spell you may see:

> **Zzzz. This app has gone to sleep due to inactivity.**

**This is Streamlit Community Cloud, not a bug in the app.** Its free tier
**hibernates any app with no traffic for 12 hours** to conserve shared resources. What that
means in practice:

- There is **no setting and no paid Community Cloud plan** that disables hibernation.
- **Anyone** who can view the app can wake it — the page shows a *“Yes, get this app back
  up!”* button — and a cold start then takes roughly 30–60 seconds.
- GitHub commits **reset the timer only while the app is awake**; they do **not** wake an
  app that is already asleep.
- A scheduled HTTP ping can sometimes keep an awake app awake, but it is **not reliable**
  and Streamlit may treat it as abuse. Treat it as best-effort only — a workflow is
  included at `.github/workflows/keepalive.yml` (set a `HEALTHSCOPE_URL` repository
  variable to enable it).

### The reliable fix: host somewhere that stays running

HealthScope is a standard Streamlit app, so any container host works. A `Dockerfile` is
included:

```bash
docker build -t healthscope .
docker run -p 8501:8501 healthscope
```

Options that keep the process warm:

| Host | How to stay always-on |
| --- | --- |
| **Google Cloud Run** | Deploy the image with `--min-instances=1` |
| **Fly.io** | Keep at least one machine running (`min_machines_running = 1`) |
| **Render / Railway** | Paid instance type (free tiers sleep) |
| **Any small VPS** | Run the Docker image behind a reverse proxy |

If the project is educational or non-profit, Streamlit also has a
[*“good for the world”*](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
programme that can adjust settings for qualifying apps.

> Note: Hugging Face Spaces also sleeps (after ~48h), and Render's free web services sleep
> after ~15 minutes — so those are not fixes, just different timers.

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