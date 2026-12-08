from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "ieee-fraud-detection" / "train_transaction.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "fraud_model.joblib"

FEATURES = [
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "TransactionDT",
]

CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
]

NUMERIC_FEATURES = [col for col in FEATURES if col not in CATEGORICAL_FEATURES]
TARGET = "isFraud"


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load selected features and target from the transaction CSV."""
    df = pd.read_csv(path, usecols=FEATURES + [TARGET])
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)
    return X, y


def preprocess_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, OrdinalEncoder, SimpleImputer]:
    """Encode categorical columns and impute missing values using training statistics only."""
    X_train = X_train.copy()
    X_test = X_test.copy()

    for col in CATEGORICAL_FEATURES:
        X_train[col] = X_train[col].fillna("missing").astype(str)
        X_test[col] = X_test[col].fillna("missing").astype(str)

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.float32,
    )
    X_train[CATEGORICAL_FEATURES] = encoder.fit_transform(X_train[CATEGORICAL_FEATURES])
    X_test[CATEGORICAL_FEATURES] = encoder.transform(X_test[CATEGORICAL_FEATURES])

    imputer = SimpleImputer(strategy="median")
    X_train[NUMERIC_FEATURES] = imputer.fit_transform(X_train[NUMERIC_FEATURES])
    X_test[NUMERIC_FEATURES] = imputer.transform(X_test[NUMERIC_FEATURES])

    return (
        X_train.astype(np.float32),
        X_test.astype(np.float32),
        encoder,
        imputer,
    )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {DATA_PATH}...")
    X, y = load_data(DATA_PATH)
    print(f"Loaded {len(X):,} rows with {X.shape[1]} features (fraud rate: {y.mean():.4%}).")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    print(f"Train split: {len(X_train):,} rows | Test split: {len(X_test):,} rows")

    X_train_proc, X_test_proc, encoder, imputer = preprocess_splits(X_train, X_test)

    print("Applying SMOTE to training split...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_proc, y_train)
    print(
        f"Resampled train split: {len(X_train_res):,} rows "
        f"(class counts: {dict(pd.Series(y_train_res).value_counts().sort_index())})"
    )

    print("Training XGBClassifier on CUDA...")
    model = XGBClassifier(
        tree_method="hist",
        device="cuda",
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        eval_metric="aucpr",
    )
    model.fit(X_train_res, y_train_res)

    y_prob = model.predict_proba(X_test_proc)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    pr_auc = average_precision_score(y_test, y_prob)

    print("\n--- Evaluation on 20% Test Split ---")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    artifact = {
        "model": model,
        "encoder": encoder,
        "imputer": imputer,
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "metrics": {
            "precision": float(precision),
            "recall": float(recall),
            "pr_auc": float(pr_auc),
        },
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved model and encoders to {MODEL_PATH}")


if __name__ == "__main__":
    main()
