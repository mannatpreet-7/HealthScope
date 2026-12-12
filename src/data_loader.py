"""Dataset loading for HealthScope.

Resolution order:

1. the CSV bundled under ``data/diabetes.csv`` (used by the app, keeps the
   project fully offline and reproducible);
2. a public remote mirror, which is cached locally on first success;
3. a deterministic synthetic sample with the same schema, so the app still
   runs if the file is missing and there is no network access.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src.config import FEATURES, TARGET

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
LOCAL_CSV = os.path.join(DATA_DIR, "diabetes.csv")

PRIMARY_URL = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
MIRROR_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"

_COLUMNS = FEATURES + [TARGET]


def load_raw_data() -> pd.DataFrame:
    """Return the raw dataframe (values are *not* cleaned here)."""
    if os.path.exists(LOCAL_CSV):
        return _ensure_schema(pd.read_csv(LOCAL_CSV))

    for url in (PRIMARY_URL, MIRROR_URL):
        try:
            df = pd.read_csv(url)
            df = _ensure_schema(df)
            os.makedirs(DATA_DIR, exist_ok=True)
            df.to_csv(LOCAL_CSV, index=False)
            return df
        except Exception:
            continue

    return _synthetic_dataframe()


def _ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only known columns, in a stable order, with numeric dtypes."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in _COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    df = df[_COLUMNS]
    for col in _COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.reset_index(drop=True)


def _synthetic_dataframe(n: int = 768, seed: int = 42) -> pd.DataFrame:
    """Create a schema-compatible sample with realistic correlations.

    Only used as an offline fallback; it is deterministic so results are stable.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(33, 12, n), 21, 81).round()
    pregnancies = np.clip(rng.poisson(3.3, n), 0, 15)
    bmi = np.clip(27.5 + 0.05 * (age - 33) + rng.normal(0, 6.0, n), 18, 55).round(1)
    glucose = np.clip(
        98 + 1.15 * (bmi - 27.5) + 0.55 * (age - 33) + rng.normal(0, 24, n), 55, 200
    ).round()
    blood_pressure = np.clip(rng.normal(72, 12, n), 24, 122).round()
    skin_thickness = np.clip(rng.normal(29, 10, n), 7, 60).round()
    insulin = np.clip(rng.lognormal(3.6, 0.55, n), 14, 500).round()
    pedigree = np.clip(rng.lognormal(-0.95, 0.45, n), 0.05, 2.5).round(3)

    logit = (
        -10.0
        + 0.055 * glucose
        + 0.08 * bmi
        + 0.02 * age
        + 0.8 * pedigree
        + 0.10 * pregnancies
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    outcome = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": pedigree,
            "Age": age,
            "Outcome": outcome,
        }
    )

    # Missing measurements are encoded as 0 in the original data.
    missing_rates = {
        "SkinThickness": 0.29,
        "Insulin": 0.48,
        "BloodPressure": 0.045,
        "BMI": 0.014,
        "Glucose": 0.007,
    }
    for col, rate in missing_rates.items():
        df.loc[rng.random(n) < rate, col] = 0

    return df[_COLUMNS]
