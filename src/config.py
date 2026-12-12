"""Central configuration for HealthScope.

Holds the dataset schema, human friendly labels and shared copy so that every
module and view stays consistent. Keeping this in one place makes the project
easy to adapt to a different dataset.
"""

from __future__ import annotations

APP_NAME = "HealthScope"
APP_TAGLINE = "Healthcare analytics & diabetes risk prediction"

DATASET_NAME = "Pima Indians Diabetes Database"
DATASET_SOURCE = "UCI Machine Learning Repository / NIDDK"

TARGET = "Outcome"

# Order matters: it is the column order used by the model pipeline.
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# A recorded value of 0 is not physiologically possible for these measurements;
# in the original study it encodes a missing measurement.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

FEATURE_LABELS = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose",
    "BloodPressure": "Blood Pressure",
    "SkinThickness": "Skin Thickness",
    "Insulin": "Insulin",
    "BMI": "BMI",
    "DiabetesPedigreeFunction": "Diabetes Pedigree",
    "Age": "Age",
}

FEATURE_UNITS = {
    "Pregnancies": "count",
    "Glucose": "mg/dL",
    "BloodPressure": "mm Hg",
    "SkinThickness": "mm",
    "Insulin": "µU/mL",
    "BMI": "kg/m²",
    "DiabetesPedigreeFunction": "score",
    "Age": "years",
}

FEATURE_HELP = {
    "Pregnancies": "Number of times pregnant.",
    "Glucose": "Plasma glucose concentration from a 2-hour oral glucose tolerance test.",
    "BloodPressure": "Diastolic blood pressure.",
    "SkinThickness": "Triceps skin fold thickness.",
    "Insulin": "2-hour serum insulin.",
    "BMI": "Body mass index (weight in kg / height in m²).",
    "DiabetesPedigreeFunction": "Family-history based score of diabetes likelihood.",
    "Age": "Age in years.",
}

DISCLAIMER = (
    "**Medical disclaimer.** HealthScope is an informational analytics tool. "
    "Its models are trained on a small historical research dataset and must **not** "
    "be used for clinical decision-making, diagnosis, or treatment. Predictions are "
    "statistical estimates, not medical advice. Always consult a qualified healthcare "
    "professional about your health."
)
