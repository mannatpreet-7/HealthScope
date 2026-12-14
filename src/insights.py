"""Derived statistics and written insights.

These helpers turn the cleaned dataframe into the kind of plain-language
observations a stakeholder would want to read, always quoting the real numbers.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import pandas as pd

from src.config import FEATURE_LABELS, FEATURES, TARGET


def summary_statistics(df: pd.DataFrame) -> Dict[str, float]:
    n = len(df)
    prevalence = float(df[TARGET].mean()) if n else float("nan")
    return {
        "n_patients": int(n),
        "n_features": len(FEATURES),
        "n_diabetes": int(df[TARGET].sum()),
        "prevalence": prevalence,
        "mean_age": float(df["Age"].mean()),
        "mean_bmi": float(df["BMI"].mean()),
        "mean_glucose": float(df["Glucose"].mean()),
        "mean_glucose_diabetes": float(df.loc[df[TARGET] == 1, "Glucose"].mean()),
        "mean_glucose_no_diabetes": float(df.loc[df[TARGET] == 0, "Glucose"].mean()),
        "mean_bmi_diabetes": float(df.loc[df[TARGET] == 1, "BMI"].mean()),
        "mean_bmi_no_diabetes": float(df.loc[df[TARGET] == 0, "BMI"].mean()),
        "mean_age_diabetes": float(df.loc[df[TARGET] == 1, "Age"].mean()),
        "mean_age_no_diabetes": float(df.loc[df[TARGET] == 0, "Age"].mean()),
    }


def top_correlations(df: pd.DataFrame, n: int = 8) -> pd.Series:
    """Features most linearly associated with the target (by |correlation|)."""
    corr = df[FEATURES + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET)
    return corr.reindex(corr.abs().sort_values(ascending=False).index).head(n)


def class_means(df: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    columns = list(columns or FEATURES)
    grouped = df.groupby(TARGET)[columns].mean().T
    grouped.columns = ["No diabetes", "Diabetes"]
    grouped["Difference"] = grouped["Diabetes"] - grouped["No diabetes"]
    return grouped.round(2)


def prevalence_by_category(
    df: pd.DataFrame,
    column: str,
    bins: Sequence[float],
    labels: Sequence[str],
) -> pd.DataFrame:
    subset = df[[column, TARGET]].dropna()
    groups = pd.cut(subset[column], bins=list(bins), labels=list(labels), include_lowest=True)
    out = subset.groupby(groups, observed=True)[TARGET].agg(["mean", "count"])
    out["mean"] = (out["mean"] * 100).round(1)
    out.columns = ["Diabetes rate (%)", "Patients"]
    out.index.name = column
    return out


def narrative_insights(df: pd.DataFrame) -> List[str]:
    """A handful of data-driven observations, rendered as Markdown bullets."""
    stats = summary_statistics(df)
    corr = top_correlations(df, n=3)

    insights: List[str] = []

    insights.append(
        f"**Class balance.** {stats['n_diabetes']} of {stats['n_patients']} patients "
        f"({stats['prevalence'] * 100:.1f}%) are positive for diabetes, so the dataset is "
        "moderately imbalanced - accuracy alone is misleading and recall/F1 matter."
    )

    top_feature = corr.index[0]
    insights.append(
        f"**Strongest single signal.** {top_feature} has the highest correlation with the "
        f"outcome (r = {corr.iloc[0]:.2f}). Mean glucose is "
        f"{stats['mean_glucose_diabetes']:.0f} mg/dL for diabetic patients versus "
        f"{stats['mean_glucose_no_diabetes']:.0f} mg/dL for non-diabetic patients."
    )

    insights.append(
        f"**Body composition & age.** Patients with diabetes have a higher mean BMI "
        f"({stats['mean_bmi_diabetes']:.1f} vs {stats['mean_bmi_no_diabetes']:.1f} kg/m²) and "
        f"are older ({stats['mean_age_diabetes']:.0f} vs {stats['mean_age_no_diabetes']:.0f} years)."
    )

    missing_share = 100 * df["Insulin"].isna().mean()
    insights.append(
        f"**Data quality.** Insulin and skin thickness are frequently unrecorded "
        f"(Insulin missing in {missing_share:.0f}% of rows), so the models lean more on "
        "glucose and BMI."
    )

    return insights


def cohort_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Basic cohort statistics that do not require an outcome column."""
    return {
        "n_patients": int(len(df)),
        "n_features": len(FEATURES),
        "mean_glucose": float(df["Glucose"].mean()),
        "mean_bmi": float(df["BMI"].mean()),
        "mean_age": float(df["Age"].mean()),
        "median_glucose": float(df["Glucose"].median()),
    }


def feature_insights(df: pd.DataFrame) -> List[str]:
    """Observations for a cohort that has no outcome column to model against."""
    stats = cohort_summary(df)
    missing = df[FEATURES].isna().mean().sort_values(ascending=False)
    top_missing = missing[missing > 0].head(2)

    out: List[str] = [
        f"**Cohort size.** {stats['n_patients']:,} records across {stats['n_features']} "
        f"measurements — mean glucose {stats['mean_glucose']:.0f} mg/dL, mean BMI "
        f"{stats['mean_bmi']:.1f} kg/m² and mean age {stats['mean_age']:.0f} years.",
        "**No outcome column.** Without a diabetes label the app explores this cohort "
        "and scores individual or uploaded records with the bundled model, but it "
        "cannot train or evaluate a model on this dataset.",
    ]
    if len(top_missing):
        names = ", ".join(
            f"{FEATURE_LABELS.get(c, c)} ({v * 100:.0f}%)" for c, v in top_missing.items()
        )
        out.append(f"**Completeness.** Most often unrecorded: {names}.")
    return out
