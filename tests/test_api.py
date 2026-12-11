"""Integration tests for FastAPI scoring microservice and RevOps dashboard."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_and_metrics_endpoints():
    res_health = client.get("/health")
    assert res_health.status_code == 200
    body = res_health.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True

    res_metrics = client.get("/model/metrics")
    assert res_metrics.status_code == 200
    metrics = res_metrics.json()
    assert "churn_benchmarks" in metrics
    assert "selected_churn_model" in metrics


def test_predict_single_endpoint():
    payload = {
        "account_id": "001SF000501",
        "account_name": "RedRock Carriers",
        "segment": "Mid-Market",
        "industry": "Logistics",
        "arr_usd": 64000.0,
        "contracted_vehicles": 90,
        "tenure_months": 12,
        "days_to_renewal": 24,
        "billing_overdue_days": 22,
        "nps_score": -25,
        "qbr_completed_last_90d": 0,
        "exec_sponsor_engaged": 0,
        "active_vehicles_30d": 40,
        "avg_daily_logins_30d": 8.0,
        "prior_30d_logins": 22.0,
        "safety_alerts_per_vehicle": 3.5,
        "eld_compliance_rate": 82.0,
        "api_integration_active": 0,
        "feature_adoption_score": 38.0,
        "support_tickets_30d": 7,
        "high_severity_tickets_30d": 3,
        "avg_ticket_resolution_hrs": 32.0,
        "csat_score": 2.6,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["account_id"] == "001SF000501"
    assert data["churn_risk_score"] >= 75.0
    assert data["churn_risk_tier"] == "Critical"
    assert len(data["top_risk_drivers"]) == 3
    assert len(data["top_risk_drivers_text"]) > 10
    assert data["recommended_action"]


def test_predict_batch_endpoint():
    req = {
        "accounts": [
            {
                "account_id": "001SF000101",
                "account_name": "Risky Transport",
                "active_vehicles_30d": 25,
                "contracted_vehicles": 80,
                "high_severity_tickets_30d": 3,
                "days_to_renewal": 20,
                "billing_overdue_days": 25,
                "nps_score": -30,
            },
            {
                "account_id": "001SF000102",
                "account_name": "Healthy Freight",
                "active_vehicles_30d": 78,
                "contracted_vehicles": 80,
                "high_severity_tickets_30d": 0,
                "days_to_renewal": 240,
                "billing_overdue_days": 0,
                "nps_score": 65,
            },
        ]
    }
    res = client.post("/predict/batch", json=req)
    assert res.status_code == 200
    data = res.json()
    assert data["summary"]["total_scored"] == 2
    assert len(data["predictions"]) == 2
    assert data["predictions"][0]["churn_risk_score"] > data["predictions"][1]["churn_risk_score"]


def test_sample_accounts_and_dashboard():
    res_samples = client.get("/sample-accounts")
    assert res_samples.status_code == 200
    samples = res_samples.json()
    assert len(samples["accounts"]) > 0

    res_dash = client.get("/dashboard")
    assert res_dash.status_code == 200
    assert "Salesforce Fleet Churn" in res_dash.text
