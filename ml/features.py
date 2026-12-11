"""Feature engineering shared between training and live FastAPI inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import MODEL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific telemetry, commercial, and support health features."""
    out = df.copy()

    contracted = np.maximum(out["contracted_vehicles"].astype(float), 1.0)
    prior_logins = np.maximum(out["prior_30d_logins"].astype(float), 0.0)
    tickets = np.maximum(out["support_tickets_30d"].astype(float), 0.0)

    out["vehicle_utilization_rate"] = np.clip(
        out["active_vehicles_30d"].astype(float) / contracted, 0.0, 1.5
    )
    out["login_momentum_pct"] = np.clip(
        (out["avg_daily_logins_30d"].astype(float) - prior_logins) / (prior_logins + 1.0),
        -1.0,
        2.0,
    )
    out["high_sev_ticket_ratio"] = np.clip(
        out["high_severity_tickets_30d"].astype(float) / (tickets + 1.0), 0.0, 1.0
    )
    out["renewal_urgency_flag"] = (out["days_to_renewal"].astype(float) <= 60.0).astype(int)
    out["arr_per_vehicle"] = out["arr_usd"].astype(float) / contracted

    adoption_norm = np.clip(out["feature_adoption_score"].astype(float) / 100.0, 0.0, 1.0)
    compliance_norm = np.clip(out["eld_compliance_rate"].astype(float) / 100.0, 0.0, 1.0)
    qbr_norm = np.clip(out["qbr_completed_last_90d"].astype(float), 0.0, 1.0)
    sponsor_norm = np.clip(out["exec_sponsor_engaged"].astype(float), 0.0, 1.0)

    out["engagement_health_index"] = (
        0.35 * adoption_norm
        + 0.25 * compliance_norm
        + 0.20 * qbr_norm
        + 0.20 * sponsor_norm
    )

    return out


def prepare_model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features and return columns ordered strictly as MODEL_FEATURES."""
    enriched = engineer_features(df)
    return enriched[MODEL_FEATURES]
