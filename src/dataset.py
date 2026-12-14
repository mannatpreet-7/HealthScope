"""Dataset handling: the bundled sample plus user-uploaded CSV import.

Parsing, schema matching and validation are kept as pure functions so they can be
reused and tested independently of Streamlit. The Streamlit wiring (session
state, caching, rendering) lives in ``app.py`` and ``src/views/dataset.py``.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    COLUMN_ALIASES,
    FEATURES,
    FEATURE_LABELS,
    TARGET,
    TARGET_ALIASES,
)
from src.preprocessing import clean_data


# --- Types -----------------------------------------------------------------
@dataclass
class Dataset:
    """A cohort of patient records, either bundled or uploaded."""

    id: str
    name: str
    source: str                 # "Bundled sample" | "Uploaded file"
    raw: pd.DataFrame
    clean: pd.DataFrame
    has_target: bool
    is_builtin: bool = False
    origin: str = ""            # original filename, for uploads
    notes: List[str] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return int(len(self.clean))

    @property
    def n_features(self) -> int:
        return len(FEATURES)


@dataclass
class AnalysisContext:
    """Everything a view needs: the cohort and the (optional) trained models."""

    dataset: Dataset
    experiment: Optional[object]
    model_source: str
    model_from_dataset: bool = True


# --- Small helpers ---------------------------------------------------------
def _key(name: str) -> str:
    """Normalise a column name for matching: lowercase, alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV/TSV into a dataframe with cleaned column names."""
    low = filename.lower()
    if low.endswith((".xlsx", ".xls", ".ods")):
        raise ValueError(
            "Excel and OpenDocument files are not supported — export the sheet "
            "to CSV first."
        )
    seps = ["\t"] if low.endswith((".tsv", ".tab")) else [None, ","]
    last_err: Optional[Exception] = None
    for encoding in ("utf-8-sig", "latin-1"):
        for sep in seps:
            try:
                frame = pd.read_csv(
                    io.BytesIO(data),
                    sep=sep,
                    engine="python" if sep is None else "c",
                    encoding=encoding,
                )
                if frame.shape[1] >= 1:
                    frame.columns = [str(c).strip() for c in frame.columns]
                    return frame
            except Exception as exc:  # noqa: BLE001 - report the reason back to the user
                last_err = exc
    raise ValueError(f"Could not parse the file as CSV ({last_err}).")


def suggest_mapping(columns) -> Dict[str, Optional[str]]:
    """Best-effort auto-match of uploaded columns onto the canonical features."""
    lookup: Dict[str, str] = {}
    for col in columns:
        lookup.setdefault(_key(col), col)

    available = set(lookup)
    mapping: Dict[str, Optional[str]] = {}
    for feature in FEATURES:
        match = None
        for candidate in [feature, *COLUMN_ALIASES.get(feature, [])]:
            key = _key(candidate)
            if key in available:
                match = lookup[key]
                break
        mapping[feature] = match
    return mapping


def suggest_target(columns) -> Optional[str]:
    lookup: Dict[str, str] = {_key(col): col for col in columns}
    for candidate in TARGET_ALIASES:
        key = _key(candidate)
        if key in lookup:
            return lookup[key]
    return None


def _coerce(frame: pd.DataFrame, columns) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Coerce columns to numeric, returning how many values became non-numeric."""
    out = frame.copy()
    issues: Dict[str, int] = {}
    for col in columns:
        before = int(out[col].isna().sum())
        out[col] = pd.to_numeric(out[col], errors="coerce")
        after = int(out[col].isna().sum())
        if after - before > 0:
            issues[col] = after - before
    return out, issues


def _binarise_target(series: pd.Series) -> Tuple[pd.Series, List[str]]:
    """Return a 0/1 target plus any notes about how the values were interpreted."""
    notes: List[str] = []
    values = pd.to_numeric(series, errors="coerce")
    uniques = sorted(v for v in values.dropna().unique())
    if uniques and set(uniques) <= {0, 1}:
        return values.astype("float"), notes

    lowered = series.astype("string").str.strip().str.lower()
    yes = {"1", "yes", "y", "true", "positive", "pos", "diabetes", "diabetic"}
    no = {"0", "no", "n", "false", "negative", "neg", "healthy", "non-diabetic", "nondiabetic"}
    mapped = lowered.map(lambda v: 1.0 if v in yes else (0.0 if v in no else np.nan))
    if mapped.notna().any():
        notes.append(
            "Target values were interpreted as text (positive/negative, yes/no…)."
        )
        return mapped, notes

    if len(uniques) == 2:
        lo, hi = uniques
        notes.append(f"Target recoded to 0/1 ({lo} → 0, {hi} → 1).")
        return values.map({lo: 0.0, hi: 1.0}), notes

    raise ValueError(
        "The outcome column must be binary (0/1, yes/no, or two distinct values)."
    )


# --- Building a dataset from an upload -------------------------------------
def build_dataset(
    upload: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    target_col: Optional[str],
    filename: str,
    *,
    name: Optional[str] = None,
) -> Dataset:
    """Assemble a :class:`Dataset` from an uploaded frame and a column mapping."""
    missing = [f for f in FEATURES if not mapping.get(f)]
    if missing:
        readable = ", ".join(FEATURE_LABELS[f] for f in missing)
        raise ValueError(f"Still missing required columns: {readable}.")

    selected: Dict[str, pd.Series] = {f: upload[mapping[f]] for f in FEATURES}
    frame = pd.DataFrame(selected)
    notes: List[str] = []

    frame, issues = _coerce(frame, FEATURES)
    if issues:
        readable = ", ".join(f"{FEATURE_LABELS.get(c, c)} ({n})" for c, n in issues.items())
        notes.append(f"Non-numeric values were treated as missing: {readable}.")

    # The outcome is binarised from its original values *before* any numeric
    # coercion, so labels such as "yes"/"no" survive.
    has_target = bool(target_col)
    if has_target:
        target_series, target_notes = _binarise_target(upload[target_col])
        notes.extend(target_notes)
        frame[TARGET] = target_series

    # Drop rows where every feature is missing - they carry no information.
    frame = frame.dropna(subset=FEATURES, how="all")

    if has_target:
        frame = frame.dropna(subset=[TARGET])

    if frame.empty:
        raise ValueError("No usable rows remained after cleaning the upload.")

    raw = frame.reset_index(drop=True)
    clean = clean_data(raw)

    if clean.empty:
        raise ValueError("No usable rows remained after removing duplicates and NaNs.")

    if has_target and clean[TARGET].nunique() < 2:
        notes.append(
            "Only one outcome class is present, so model training is unavailable — "
            "exploration still works."
        )

    return Dataset(
        id=dataset_id(clean, name or filename),
        name=name or _pretty_name(filename),
        source="Uploaded file",
        raw=raw,
        clean=clean,
        has_target=has_target,
        is_builtin=False,
        origin=filename,
        notes=notes,
    )


def dataset_id(clean: pd.DataFrame, name: str) -> str:
    """Stable content fingerprint, used as the model-cache key."""
    digest = hashlib.md5()
    digest.update(name.encode("utf-8"))
    digest.update(str(clean.shape).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(clean, index=True).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def _pretty_name(filename: str) -> str:
    stem = re.sub(r"\.(csv|tsv|tab|txt)$", "", filename, flags=re.IGNORECASE)
    stem = stem.replace("_", " ").replace("-", " ").strip()
    return stem.title() if stem else "Uploaded dataset"


# --- Reporting -------------------------------------------------------------
def profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-column completeness summary for the data-quality view."""
    rows = []
    n = max(len(frame), 1)
    for col in FEATURES:
        if col not in frame.columns:
            continue
        series = frame[col]
        present = int(series.notna().sum())
        rows.append(
            {
                "Feature": FEATURE_LABELS.get(col, col),
                "Present": present,
                "Missing": int(n - present),
                "Missing (%)": round(100 * (n - present) / n, 1),
                "Min": round(float(series.min()), 2) if present else np.nan,
                "Median": round(float(series.median()), 2) if present else np.nan,
                "Max": round(float(series.max()), 2) if present else np.nan,
            }
        )
    return pd.DataFrame(rows)


def template_csv() -> bytes:
    """A ready-to-fill CSV template matching the expected schema."""
    example = {
        "Pregnancies": 1,
        "Glucose": 120,
        "BloodPressure": 70,
        "SkinThickness": 25,
        "Insulin": 100,
        "BMI": 28.5,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 33,
        TARGET: 0,
    }
    buffer = io.StringIO()
    pd.DataFrame([example]).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")
