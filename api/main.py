"""FastAPI scoring microservice and RevOps dashboard server."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from api.schemas import (
    AccountFeaturesInput,
    AccountPredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchSummary,
    HealthResponse,
)
from ml.config import (
    BASELINE_STATS_PATH,
    CHURN_MODEL_PATH,
    EXPANSION_MODEL_PATH,
    METRICS_PATH,
    MODEL_VERSION,
    SAMPLE_DATA_PATH,
)
from ml.explainer import explain_account
from ml.train import run_training

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ModelRegistry:
    """In-memory holder for trained churn/expansion models and baselines."""

    def __init__(self) -> None:
        self.churn_model: Any = None
        self.expansion_model: Any = None
        self.baseline_stats: dict[str, float] = {}
        self.metrics: dict[str, Any] = {}
        self.loaded: bool = False

    def load(self) -> None:
        if not (
            CHURN_MODEL_PATH.exists()
            and EXPANSION_MODEL_PATH.exists()
            and BASELINE_STATS_PATH.exists()
            and METRICS_PATH.exists()
        ):
            run_training()

        self.churn_model = joblib.load(CHURN_MODEL_PATH)
        self.expansion_model = joblib.load(EXPANSION_MODEL_PATH)
        with open(BASELINE_STATS_PATH, "r", encoding="utf-8") as f:
            self.baseline_stats = json.load(f)
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            self.metrics = json.load(f)
        self.loaded = True


registry = ModelRegistry()


def _ensure_loaded() -> None:
    if not registry.loaded:
        registry.load()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(
    title="Salesforce Fleet Churn & Expansion Intelligence API",
    description=(
        "Real-time & batch ML scoring engine for B2B Fleet SaaS accounts, "
        "serving Salesforce Apex callouts, LWCs, and RevOps teams."
    ),
    version=MODEL_VERSION,
    lifespan=lifespan,
)


def _score_single(payload: AccountFeaturesInput) -> AccountPredictionResponse:
    _ensure_loaded()
    t0 = time.perf_counter()
    raw = payload.model_dump()
    result = explain_account(
        account_dict=raw,
        churn_model=registry.churn_model,
        expansion_model=registry.expansion_model,
        baseline_stats=registry.baseline_stats,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    drivers_text = "\n".join(f"- {d['description']}" for d in result["top_risk_drivers"])
    return AccountPredictionResponse(
        account_id=payload.account_id,
        account_name=payload.account_name,
        arr_usd=payload.arr_usd,
        churn_risk_score=result["churn_risk_score"],
        churn_risk_tier=result["churn_risk_tier"],
        expansion_propensity=result["expansion_propensity"],
        top_risk_drivers=result["top_risk_drivers"],
        top_risk_drivers_text=drivers_text,
        recommended_action=result["recommended_action"],
        model_version=MODEL_VERSION,
        latency_ms=latency_ms,
    )


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    _ensure_loaded()
    return HealthResponse(status="ok", models_loaded=registry.loaded, model_version=MODEL_VERSION)


@app.get("/model/metrics")
def get_model_metrics() -> dict[str, Any]:
    _ensure_loaded()
    return registry.metrics


@app.post("/predict", response_model=AccountPredictionResponse)
def predict_single(account: AccountFeaturesInput) -> AccountPredictionResponse:
    return _score_single(account)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    _ensure_loaded()
    t0 = time.perf_counter()
    predictions = [_score_single(item) for item in request.accounts]
    total_scored = len(predictions)
    critical_count = sum(1 for p in predictions if p.churn_risk_tier == "Critical")
    high_count = sum(1 for p in predictions if p.churn_risk_tier == "High")
    arr_at_risk = round(
        sum(p.arr_usd for p in predictions if p.churn_risk_tier in {"Critical", "High"}), 2
    )
    avg_score = round(sum(p.churn_risk_score for p in predictions) / max(total_scored, 1), 2)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return BatchPredictionResponse(
        predictions=predictions,
        summary=BatchSummary(
            total_scored=total_scored,
            critical_count=critical_count,
            high_count=high_count,
            total_arr_at_risk_usd=arr_at_risk,
            avg_churn_score=avg_score,
        ),
        model_version=MODEL_VERSION,
        latency_ms=latency_ms,
    )


@app.get("/sample-accounts")
def get_sample_accounts() -> dict[str, Any]:
    _ensure_loaded()
    if not SAMPLE_DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample accounts file not found.")

    df = pd.read_csv(SAMPLE_DATA_PATH).head(30)
    records = df.to_dict(orient="records")
    scored_rows = []
    for rec in records:
        model_input = AccountFeaturesInput(**{k: rec[k] for k in AccountFeaturesInput.model_fields if k in rec})
        pred = _score_single(model_input)
        scored_rows.append(
            {
                "input": model_input.model_dump(),
                "prediction": pred.model_dump(),
            }
        )

    scored_rows.sort(key=lambda r: r["prediction"]["churn_risk_score"], reverse=True)
    critical_count = sum(1 for r in scored_rows if r["prediction"]["churn_risk_tier"] == "Critical")
    arr_at_risk = round(
        sum(
            r["prediction"]["arr_usd"]
            for r in scored_rows
            if r["prediction"]["churn_risk_tier"] in {"Critical", "High"}
        ),
        2,
    )
    return {
        "accounts": scored_rows,
        "summary": {
            "total_accounts": len(scored_rows),
            "critical_count": critical_count,
            "arr_at_risk_usd": arr_at_risk,
        },
        "metrics": registry.metrics,
    }


@app.get("/")
@app.get("/dashboard")
def serve_dashboard() -> FileResponse:
    dashboard_file = STATIC_DIR / "dashboard.html"
    if not dashboard_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard HTML not found.")
    return FileResponse(dashboard_file)
