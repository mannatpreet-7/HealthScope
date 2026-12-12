"""Cleaning and leak-free preprocessing.

Two kinds of "cleaning" happen here and the distinction matters:

* **Domain cleaning** (``clean_data``) encodes facts about the measurements, not
  about the sample - e.g. a glucose reading of 0 is physically impossible and
  really means "missing". Because it uses no statistical information from the
  data it is safe to apply before splitting.
* **Statistical preprocessing** (imputation, scaling) is wrapped inside an
  sklearn ``Pipeline`` so it is only ever *fit* on the training fold. This is
  what prevents data leakage: the median used for imputation and the mean/std
  used for scaling are learned from training data alone and reused on test data.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES, TARGET, ZERO_AS_MISSING


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, domain-driven cleaning (no fitted statistics).

    - trim column names
    - replace physiologically impossible zeros with ``NaN`` (missing)
    - drop exact duplicate records
    """
    clean = df.copy()
    clean.columns = [str(c).strip() for c in clean.columns]

    for col in ZERO_AS_MISSING:
        if col in clean.columns:
            clean[col] = clean[col].mask(clean[col] == 0)

    if TARGET in clean.columns:
        clean = clean.dropna(subset=[TARGET])

    clean = clean.drop_duplicates().reset_index(drop=True)
    return clean


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` with ``X`` containing NaNs to be imputed downstream."""
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Median imputation followed by standardisation, fit per training fold."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", numeric, FEATURES)],
        remainder="drop",
    )


def build_pipeline(estimator) -> Pipeline:
    """Bundle preprocessing and an estimator into a single leak-free pipeline."""
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("model", estimator)])


def missing_value_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    """Summarise how many values were flagged missing during cleaning."""
    rows = []
    for col in ZERO_AS_MISSING:
        encoded_zeros = int((raw_df[col] == 0).sum()) if col in raw_df.columns else 0
        still_missing = int(clean_df[col].isna().sum()) if col in clean_df.columns else 0
        rows.append(
            {
                "Feature": col,
                "Missing (encoded as 0)": encoded_zeros,
                "Missing (%)": round(100 * encoded_zeros / max(len(raw_df), 1), 1),
                "Total missing": max(encoded_zeros, still_missing),
            }
        )
    report = pd.DataFrame(rows).sort_values("Missing (%)", ascending=False)
    return report.reset_index(drop=True)
