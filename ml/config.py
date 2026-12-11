"""Configuration constants, feature schemas, and paths for the ML pipeline."""

from pathlib import Path

RANDOM_SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DOCS_ASSETS_DIR = ROOT_DIR / "docs" / "assets"

FULL_DATA_PATH = DATA_DIR / "fleet_accounts.csv"
SAMPLE_DATA_PATH = DATA_DIR / "sample_accounts.csv"
CHURN_MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
EXPANSION_MODEL_PATH = ARTIFACTS_DIR / "expansion_model.joblib"
BASELINE_STATS_PATH = ARTIFACTS_DIR / "baseline_stats.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

SNAPSHOT_QUARTERS = [
    "2025-Q1",
    "2025-Q2",
    "2025-Q3",
    "2025-Q4",
    "2026-Q1",
    "2026-Q2",
]
TRAIN_QUARTERS = ["2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4", "2026-Q1"]
TEST_QUARTERS = ["2026-Q2"]

CATEGORICAL_FEATURES = ["segment", "industry"]

NUMERIC_RAW_FEATURES = [
    "arr_usd",
    "contracted_vehicles",
    "tenure_months",
    "days_to_renewal",
    "billing_overdue_days",
    "nps_score",
    "qbr_completed_last_90d",
    "exec_sponsor_engaged",
    "active_vehicles_30d",
    "avg_daily_logins_30d",
    "prior_30d_logins",
    "safety_alerts_per_vehicle",
    "eld_compliance_rate",
    "api_integration_active",
    "feature_adoption_score",
    "support_tickets_30d",
    "high_severity_tickets_30d",
    "avg_ticket_resolution_hrs",
    "csat_score",
]

ENGINEERED_FEATURES = [
    "vehicle_utilization_rate",
    "login_momentum_pct",
    "high_sev_ticket_ratio",
    "renewal_urgency_flag",
    "arr_per_vehicle",
    "engagement_health_index",
]

MODEL_NUMERIC_FEATURES = NUMERIC_RAW_FEATURES + ENGINEERED_FEATURES
MODEL_FEATURES = CATEGORICAL_FEATURES + MODEL_NUMERIC_FEATURES

RISK_TIERS = [
    ("Critical", 75.0),
    ("High", 55.0),
    ("Medium", 30.0),
    ("Low", 0.0),
]

MODEL_VERSION = "1.0.0"
