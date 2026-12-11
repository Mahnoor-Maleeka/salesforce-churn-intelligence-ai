"""Tests for marginal perturbation explainability and CS playbook routing."""

from __future__ import annotations

import json

import joblib

from ml.config import BASELINE_STATS_PATH, CHURN_MODEL_PATH, EXPANSION_MODEL_PATH
from ml.explainer import assign_risk_tier, explain_account


def test_risk_tier_mapping():
    assert assign_risk_tier(85.0) == "Critical"
    assert assign_risk_tier(75.0) == "Critical"
    assert assign_risk_tier(60.0) == "High"
    assert assign_risk_tier(40.0) == "Medium"
    assert assign_risk_tier(12.0) == "Low"


def test_explainer_separates_high_and_low_risk_accounts():
    churn_model = joblib.load(CHURN_MODEL_PATH)
    expansion_model = joblib.load(EXPANSION_MODEL_PATH)
    with open(BASELINE_STATS_PATH, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    at_risk_account = {
        "account_id": "001SF000999",
        "account_name": "Distressed Haulers LLC",
        "segment": "Mid-Market",
        "industry": "Logistics",
        "arr_usd": 72000.0,
        "contracted_vehicles": 100,
        "tenure_months": 14,
        "days_to_renewal": 20,
        "billing_overdue_days": 32,
        "nps_score": -45,
        "qbr_completed_last_90d": 0,
        "exec_sponsor_engaged": 0,
        "active_vehicles_30d": 35,
        "avg_daily_logins_30d": 6.0,
        "prior_30d_logins": 26.0,
        "safety_alerts_per_vehicle": 4.2,
        "eld_compliance_rate": 78.0,
        "api_integration_active": 0,
        "feature_adoption_score": 28.0,
        "support_tickets_30d": 9,
        "high_severity_tickets_30d": 4,
        "avg_ticket_resolution_hrs": 42.0,
        "csat_score": 2.1,
    }

    healthy_account = {
        "account_id": "001SF000111",
        "account_name": "Summit Elite Carriers",
        "segment": "Enterprise",
        "industry": "Logistics",
        "arr_usd": 180000.0,
        "contracted_vehicles": 250,
        "tenure_months": 36,
        "days_to_renewal": 220,
        "billing_overdue_days": 0,
        "nps_score": 68,
        "qbr_completed_last_90d": 1,
        "exec_sponsor_engaged": 1,
        "active_vehicles_30d": 245,
        "avg_daily_logins_30d": 58.0,
        "prior_30d_logins": 42.0,
        "safety_alerts_per_vehicle": 1.1,
        "eld_compliance_rate": 98.5,
        "api_integration_active": 1,
        "feature_adoption_score": 91.0,
        "support_tickets_30d": 1,
        "high_severity_tickets_30d": 0,
        "avg_ticket_resolution_hrs": 6.5,
        "csat_score": 4.8,
    }

    risky_out = explain_account(at_risk_account, churn_model, expansion_model, baseline)
    healthy_out = explain_account(healthy_account, churn_model, expansion_model, baseline)

    assert risky_out["churn_risk_score"] >= 75.0
    assert risky_out["churn_risk_tier"] == "Critical"
    assert len(risky_out["top_risk_drivers"]) == 3
    assert all(d["description"] for d in risky_out["top_risk_drivers"])
    assert "Save Play" in risky_out["recommended_action"]

    assert healthy_out["churn_risk_score"] < 25.0
    assert healthy_out["churn_risk_tier"] == "Low"
    assert healthy_out["expansion_propensity"] > risky_out["expansion_propensity"]
