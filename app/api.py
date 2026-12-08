from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.joblib"


class TransactionRequest(BaseModel):
    TransactionAmt: float = Field(..., ge=0)
    ProductCD: str
    card1: float
    card2: Optional[float] = None
    card3: Optional[float] = None
    card4: Optional[str] = None
    card5: Optional[float] = None
    card6: Optional[str] = None
    addr1: Optional[float] = None
    addr2: Optional[float] = None
    P_emaildomain: Optional[str] = None
    R_emaildomain: Optional[str] = None
    TransactionDT: float = Field(..., ge=0)


class PredictionResponse(BaseModel):
    fraud_probability: float
    decision: Literal["APPROVE", "FLAG_FOR_REVIEW", "BLOCK"]


def classify_decision(probability: float) -> Literal["APPROVE", "FLAG_FOR_REVIEW", "BLOCK"]:
    """Map fraud probability to an actionable decision tier."""
    if probability < 0.30:
        return "APPROVE"
    if probability <= 0.75:
        return "FLAG_FOR_REVIEW"
    return "BLOCK"


def preprocess_transaction(payload: TransactionRequest, artifact: dict) -> pd.DataFrame:
    """Transform a single transaction payload using saved encoder and imputer."""
    features = artifact["features"]
    cat_cols = artifact["categorical_features"]
    num_cols = artifact["numeric_features"]

    row = pd.DataFrame([payload.model_dump()])[features]

    for col in cat_cols:
        row[col] = row[col].fillna("missing").astype(str)

    row[cat_cols] = artifact["encoder"].transform(row[cat_cols])
    row[num_cols] = artifact["imputer"].transform(row[num_cols])

    return row.astype(np.float32)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}")

    artifact = joblib.load(MODEL_PATH)
    artifact["model"].set_params(device="cpu")
    app.state.artifact = artifact
    try:
        yield
    finally:
        app.state.artifact = None


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    loaded = getattr(request.app.state, "artifact", None) is not None
    return {"status": "ok" if loaded else "uninitialized"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionRequest, request: Request) -> PredictionResponse:
    artifact = getattr(request.app.state, "artifact", None)
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    features_df = preprocess_transaction(payload, artifact)
    prob = float(artifact["model"].predict_proba(features_df)[0, 1])

    return PredictionResponse(
        fraud_probability=round(prob, 6),
        decision=classify_decision(prob),
    )
