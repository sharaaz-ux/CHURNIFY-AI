"""
data_preprocessing.py
---------------------
Handles all data ingestion, validation, cleaning, encoding, and scaling
for the Churnify AI – Customer Churn Prediction System.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")


# ── Column schema ──────────────────────────────────────────────────────────────
REQUIRED_COLUMNS = ["tenure", "monthly_charges", "total_charges", "churn"]

OPTIONAL_COLUMNS = [
    "customer_id", "gender", "senior_citizen", "partner", "dependents",
    "phone_service", "multiple_lines", "internet_service", "online_security",
    "online_backup", "device_protection", "tech_support", "streaming_tv",
    "streaming_movies", "contract", "paperless_billing", "payment_method",
    "location", "customer_segment",
]

CATEGORICAL_COLUMNS = [
    "gender", "partner", "dependents", "phone_service", "multiple_lines",
    "internet_service", "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies", "contract",
    "paperless_billing", "payment_method", "location", "customer_segment",
]

NUMERIC_COLUMNS = ["tenure", "monthly_charges", "total_charges", "senior_citizen"]

COLUMN_DESCRIPTIONS = {
    "customer_id":       "Unique identifier for each customer",
    "gender":            "Customer gender (Male / Female)",
    "senior_citizen":    "Whether the customer is a senior citizen (1 = Yes, 0 = No)",
    "partner":           "Whether the customer has a partner (Yes / No)",
    "dependents":        "Whether the customer has dependents (Yes / No)",
    "tenure":            "Number of months the customer has been with the company",
    "phone_service":     "Whether the customer has a phone service (Yes / No)",
    "multiple_lines":    "Whether the customer has multiple phone lines",
    "internet_service":  "Internet service type (DSL / Fiber optic / No)",
    "online_security":   "Whether the customer has online security add-on",
    "online_backup":     "Whether the customer has online backup add-on",
    "device_protection": "Whether the customer has device protection",
    "tech_support":      "Whether the customer has tech support",
    "streaming_tv":      "Whether the customer streams TV",
    "streaming_movies":  "Whether the customer streams movies",
    "contract":          "Contract type (Month-to-month / One year / Two year)",
    "paperless_billing": "Whether the customer uses paperless billing",
    "payment_method":    "Payment method used by the customer",
    "monthly_charges":   "Amount charged to the customer monthly (USD)",
    "total_charges":     "Total amount charged to the customer (USD)",
    "location":          "Geographic location / region of the customer",
    "customer_segment":  "Business segment (Consumer / SMB / Enterprise)",
    "churn":             "Whether the customer churned (Yes / No) — target variable",
}


# ── Schema validation ──────────────────────────────────────────────────────────

def validate_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Check that the uploaded DataFrame contains the minimum required columns.

    Returns
    -------
    (is_valid, missing_columns)
    """
    df_cols_lower = [c.lower() for c in df.columns]
    missing = [col for col in REQUIRED_COLUMNS if col not in df_cols_lower]
    return len(missing) == 0, missing


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and strip whitespace from all column names."""
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


# ── Missing-value handling ─────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:
    - Numeric  → median
    - Categorical → most frequent (mode)
    """
    df = df.copy()

    # total_charges may arrive as object/string when it contains spaces
    if "total_charges" in df.columns:
        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols     = df.select_dtypes(include=["object"]).columns.tolist()

    if numeric_cols:
        num_imputer = SimpleImputer(strategy="median")
        df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

    return df


# ── Target encoding ────────────────────────────────────────────────────────────

def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convert churn column to binary integer (1 = churned, 0 = retained)."""
    df = df.copy()
    churn = df["churn"].astype(str).str.strip().str.lower()
    mapping = {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
    df["churn"] = churn.map(mapping).fillna(0).astype(int)
    return df


# ── Feature engineering & encoding ────────────────────────────────────────────

def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode all categorical feature columns.

    Returns
    -------
    (encoded_df, label_encoders_dict)
    """
    df = df.copy()
    encoders: dict = {}

    cat_cols = [
        c for c in CATEGORICAL_COLUMNS
        if c in df.columns and c != "churn"
    ]

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """
    Fit StandardScaler on training data and transform both train/test sets.

    Returns
    -------
    (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    return X_train_scaled, X_test_scaled, scaler


# ── Master pipeline ────────────────────────────────────────────────────────────

def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return feature columns (everything except id and target)."""
    exclude = {"customer_id", "churn"}
    return [c for c in df.columns if c not in exclude]


def preprocess_pipeline(df: pd.DataFrame) -> tuple:
    """
    End-to-end preprocessing:
    1. Standardise column names
    2. Handle missing values
    3. Encode target
    4. Encode features
    5. Return X, y, feature_cols, encoders, raw_df

    Returns
    -------
    X            : pd.DataFrame  – encoded feature matrix
    y            : pd.Series     – binary target
    feature_cols : list[str]
    encoders     : dict
    processed_df : pd.DataFrame  – fully processed (no scaling yet)
    """
    df = standardize_column_names(df)
    df = handle_missing_values(df)
    df = encode_target(df)
    df, encoders = encode_features(df)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df["churn"]

    return X, y, feature_cols, encoders, df


def preprocess_single_customer(
    customer_dict: dict,
    feature_cols: list[str],
    encoders: dict,
    scaler,
) -> pd.DataFrame:
    """
    Preprocess a single customer's data for prediction.

    Parameters
    ----------
    customer_dict : raw field-value pairs from the UI
    feature_cols  : list of feature column names used during training
    encoders      : fitted LabelEncoders
    scaler        : fitted StandardScaler

    Returns
    -------
    Scaled DataFrame ready for model.predict_proba()
    """
    row = pd.DataFrame([customer_dict])
    row.columns = [c.strip().lower().replace(" ", "_") for c in row.columns]

    # Encode categoricals
    for col, le in encoders.items():
        if col in row.columns:
            val = str(row[col].iloc[0])
            if val in le.classes_:
                row[col] = le.transform([val])[0]
            else:
                row[col] = 0  # unknown category → default

    # Ensure all training columns are present
    for col in feature_cols:
        if col not in row.columns:
            row[col] = 0

    row = row[feature_cols]
    row = row.apply(pd.to_numeric, errors="coerce").fillna(0)
    row_scaled = scaler.transform(row)
    return pd.DataFrame(row_scaled, columns=feature_cols)
