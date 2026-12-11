"""Tests for synthetic data integrity, temporal splits, and trained model quality."""

from __future__ import annotations

import json

import pandas as pd

from ml.config import (
    ARTIFACTS_DIR,
    DOCS_ASSETS_DIR,
    FULL_DATA_PATH,
    METRICS_PATH,
    TEST_QUARTERS,
    TRAIN_QUARTERS,
)
from ml.features import engineer_features
from ml.generate_data import generate_fleet_dataset


def test_dataset_generation_and_temporal_split():
    df = pd.read_csv(FULL_DATA_PATH) if FULL_DATA_PATH.exists() else generate_fleet_dataset(save=False)
    assert len(df) == 3600
    assert set(df["snapshot_quarter"].unique()) == set(TRAIN_QUARTERS + TEST_QUARTERS)

    train_df = df[df["snapshot_quarter"].isin(TRAIN_QUARTERS)]
    test_df = df[df["snapshot_quarter"].isin(TEST_QUARTERS)]
    assert set(train_df["snapshot_quarter"]).isdisjoint(set(test_df["snapshot_quarter"]))
    assert len(train_df) == 3000
    assert len(test_df) == 600


def test_feature_engineering_bounds():
    df = pd.read_csv(FULL_DATA_PATH).head(25)
    enriched = engineer_features(df)
    assert "vehicle_utilization_rate" in enriched.columns
    assert "engagement_health_index" in enriched.columns
    assert (enriched["vehicle_utilization_rate"] >= 0.0).all()
    assert (enriched["vehicle_utilization_rate"] <= 1.5).all()
    assert enriched["renewal_urgency_flag"].isin([0, 1]).all()


def test_trained_model_benchmarks_and_artifacts():
    assert METRICS_PATH.exists(), "Run `python -m ml.train` before tests."
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    best_name = metrics["selected_churn_model"]
    best = metrics["churn_benchmarks"][best_name]
    assert best["roc_auc"] >= 0.80
    assert best["top20_recall"] >= 0.50
    assert best["brier_score"] <= 0.16

    exp = metrics["expansion_model_metrics"]
    assert exp["roc_auc"] >= 0.78

    for chart_name in [
        "model_evaluation.png",
        "lift_and_calibration.png",
        "feature_importance.png",
        "arr_risk_matrix.png",
    ]:
        chart_path = DOCS_ASSETS_DIR / chart_name
        assert chart_path.exists() and chart_path.stat().st_size > 1024

    total_artifact_bytes = sum(p.stat().st_size for p in ARTIFACTS_DIR.glob("*") if p.is_file())
    assert total_artifact_bytes < 5 * 1024 * 1024
