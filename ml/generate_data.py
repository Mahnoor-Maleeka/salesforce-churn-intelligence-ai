"""Synthetic B2B Fleet SaaS + Salesforce CRM dataset generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import (
    DATA_DIR,
    FULL_DATA_PATH,
    RANDOM_SEED,
    SAMPLE_DATA_PATH,
    SNAPSHOT_QUARTERS,
)

SEGMENTS = ["Enterprise", "Mid-Market", "SMB"]
SEGMENT_PROBS = [0.22, 0.43, 0.35]

INDUSTRIES = ["Logistics", "Construction", "Field Services", "Energy", "Distribution"]
INDUSTRY_PROBS = [0.34, 0.22, 0.20, 0.12, 0.12]

COMPANY_PREFIXES = [
    "Apex", "Summit", "Titan", "Pioneer", "Frontier", "Horizon", "Atlas", "Vanguard",
    "Meridian", "Crestline", "Ironwood", "BlueRidge", "NorthStar", "Pacific", "Heartland",
    "RedRock", "Crossroads", "Keystone", "Liberty", "Metro", "Cascade", "Evergreen",
    "Silverline", "Velocity", "Beacon", "Pathfinder", "Sterling", "Cardinal", "Granite",
    "Harbor", "Prairie", "Sierra", "Coastal", "Midwest", "Solstice", "Trident",
]

COMPANY_SUFFIXES = [
    "Freight", "Hauling", "Logistics", "Transport", "Fleet Services", "Distribution",
    "Carriers", "Contractors", "Supply Co", "Transit", "Energy Services", "Builders",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def generate_fleet_dataset(
    n_rows: int = 3600,
    seed: int = RANDOM_SEED,
    save: bool = True,
) -> pd.DataFrame:
    """Generate 3,600 B2B Fleet SaaS quarterly account snapshots with churn and expansion labels."""
    rng = np.random.default_rng(seed)

    rows_per_quarter = n_rows // len(SNAPSHOT_QUARTERS)
    quarters = np.repeat(SNAPSHOT_QUARTERS, rows_per_quarter)
    if len(quarters) < n_rows:
        quarters = np.concatenate(
            [quarters, np.full(n_rows - len(quarters), SNAPSHOT_QUARTERS[-1])]
        )

    segments = rng.choice(SEGMENTS, size=n_rows, p=SEGMENT_PROBS)
    industries = rng.choice(INDUSTRIES, size=n_rows, p=INDUSTRY_PROBS)

    contracted_vehicles = np.zeros(n_rows, dtype=int)
    arr_usd = np.zeros(n_rows, dtype=float)
    for i, seg in enumerate(segments):
        if seg == "Enterprise":
            vehicles = int(rng.integers(120, 650))
            rate = rng.uniform(34.0, 52.0) * 12.0
        elif seg == "Mid-Market":
            vehicles = int(rng.integers(30, 140))
            rate = rng.uniform(38.0, 58.0) * 12.0
        else:
            vehicles = int(rng.integers(6, 35))
            rate = rng.uniform(42.0, 65.0) * 12.0
        contracted_vehicles[i] = vehicles
        arr_usd[i] = round(vehicles * rate, 2)

    tenure_months = rng.integers(2, 66, size=n_rows)
    days_to_renewal = rng.integers(5, 365, size=n_rows)

    # Latent account health factor so features correlate realistically
    latent_health = rng.normal(loc=0.25, scale=1.0, size=n_rows)
    # Slight temporal macro pressure in later quarters
    quarter_idx = np.array([SNAPSHOT_QUARTERS.index(q) for q in quarters], dtype=float)
    latent_health -= 0.04 * quarter_idx

    utilization_ratio = np.clip(
        0.78 + 0.16 * np.tanh(latent_health) + rng.normal(0, 0.11, size=n_rows),
        0.15,
        1.12,
    )
    active_vehicles_30d = np.clip(
        np.round(contracted_vehicles * utilization_ratio).astype(int),
        1,
        contracted_vehicles + 15,
    )

    prior_30d_logins = np.clip(
        np.round(
            (contracted_vehicles ** 0.55) * rng.uniform(1.8, 3.6, size=n_rows)
        ),
        2.0,
        250.0,
    )
    login_trend = np.clip(
        0.04 + 0.22 * np.tanh(latent_health) + rng.normal(0, 0.15, size=n_rows),
        -0.75,
        0.85,
    )
    avg_daily_logins_30d = np.clip(
        np.round(prior_30d_logins * (1.0 + login_trend), 1),
        0.5,
        350.0,
    )

    feature_adoption_score = np.clip(
        64.0 + 18.0 * np.tanh(latent_health) + rng.normal(0, 12.0, size=n_rows),
        10.0,
        99.0,
    ).round(1)

    eld_compliance_rate = np.clip(
        91.0 + 6.5 * np.tanh(latent_health) + rng.normal(0, 4.5, size=n_rows),
        52.0,
        100.0,
    ).round(1)

    safety_alerts_per_vehicle = np.clip(
        2.4 - 1.1 * np.tanh(latent_health) + rng.exponential(0.9, size=n_rows),
        0.1,
        12.0,
    ).round(2)

    api_prob = _sigmoid(0.35 * latent_health + np.where(segments == "Enterprise", 0.9, -0.3))
    api_integration_active = (rng.random(n_rows) < api_prob).astype(int)

    qbr_prob = _sigmoid(0.55 * latent_health + np.where(segments == "Enterprise", 0.8, -0.2))
    qbr_completed_last_90d = (rng.random(n_rows) < qbr_prob).astype(int)

    sponsor_prob = _sigmoid(0.65 * latent_health + np.where(segments == "Enterprise", 0.6, -0.3))
    exec_sponsor_engaged = (rng.random(n_rows) < sponsor_prob).astype(int)

    support_tickets_30d = np.clip(
        rng.poisson(np.maximum(0.8, 3.2 - 1.5 * np.tanh(latent_health))),
        0,
        24,
    )
    high_sev_prob = _sigmoid(-0.8 - 0.9 * latent_health)
    high_severity_tickets_30d = rng.binomial(support_tickets_30d, high_sev_prob)

    avg_ticket_resolution_hrs = np.clip(
        14.0 - 5.5 * np.tanh(latent_health) + rng.gamma(2.0, 3.5, size=n_rows),
        1.5,
        96.0,
    ).round(1)

    billing_overdue_prob = _sigmoid(-1.35 - 1.2 * latent_health)
    has_overdue = rng.random(n_rows) < billing_overdue_prob
    billing_overdue_days = np.where(
        has_overdue,
        rng.integers(5, 65, size=n_rows),
        0,
    )

    nps_score = np.clip(
        np.round(28.0 + 36.0 * np.tanh(latent_health) + rng.normal(0, 18.0, size=n_rows)),
        -100,
        100,
    ).astype(int)

    csat_score = np.clip(
        3.95 + 0.72 * np.tanh(latent_health) + rng.normal(0, 0.42, size=n_rows),
        1.0,
        5.0,
    ).round(2)

    # Derived drivers used in the true data-generating process
    util = active_vehicles_30d / np.maximum(contracted_vehicles, 1)
    login_mom = (avg_daily_logins_30d - prior_30d_logins) / (prior_30d_logins + 1.0)
    renewal_urgent = (days_to_renewal <= 60).astype(float)

    churn_logit = (
        -2.75
        + 3.6 * np.maximum(0.0, 0.72 - util)
        + 2.4 * np.maximum(0.0, -login_mom)
        + 0.85 * high_severity_tickets_30d
        + 0.05 * billing_overdue_days
        + 1.15 * renewal_urgent * np.maximum(0.0, 0.75 - util)
        + 0.55 * renewal_urgent
        + 0.028 * np.maximum(0.0, avg_ticket_resolution_hrs - 20.0)
        - 0.03 * (feature_adoption_score - 60.0)
        - 0.02 * nps_score
        - 0.55 * exec_sponsor_engaged
        - 0.45 * qbr_completed_last_90d
        - 0.50 * api_integration_active
        + np.where(segments == "SMB", 0.30, np.where(segments == "Enterprise", -0.25, 0.0))
        + rng.normal(0.0, 0.30, size=n_rows)
    )
    true_churn_prob = _sigmoid(churn_logit)
    churned = (rng.random(n_rows) < true_churn_prob).astype(int)

    expansion_logit = (
        -2.45
        + 3.4 * np.maximum(0.0, util - 0.82)
        + 1.9 * np.maximum(0.0, login_mom)
        + 0.035 * np.maximum(0.0, feature_adoption_score - 65.0)
        + 0.72 * api_integration_active
        + 0.45 * exec_sponsor_engaged
        + 0.52 * np.maximum(0.0, csat_score - 4.0)
        + 0.014 * np.maximum(0.0, nps_score)
        - 0.85 * (high_severity_tickets_30d > 0).astype(float)
        - 1.25 * (billing_overdue_days > 0).astype(float)
        - 2.5 * churned
        + rng.normal(0.0, 0.35, size=n_rows)
    )
    true_expansion_prob = _sigmoid(expansion_logit)
    will_expand = ((rng.random(n_rows) < true_expansion_prob) & (churned == 0)).astype(int)

    prefixes = rng.choice(COMPANY_PREFIXES, size=n_rows)
    suffixes = rng.choice(COMPANY_SUFFIXES, size=n_rows)
    account_ids = [f"001SF{100000 + i:06d}" for i in range(n_rows)]
    account_names = [f"{p} {s} #{100 + (i % 899)}" for i, (p, s) in enumerate(zip(prefixes, suffixes))]

    df = pd.DataFrame(
        {
            "account_id": account_ids,
            "account_name": account_names,
            "snapshot_quarter": quarters,
            "segment": segments,
            "industry": industries,
            "arr_usd": arr_usd,
            "contracted_vehicles": contracted_vehicles,
            "tenure_months": tenure_months,
            "days_to_renewal": days_to_renewal,
            "billing_overdue_days": billing_overdue_days,
            "nps_score": nps_score,
            "qbr_completed_last_90d": qbr_completed_last_90d,
            "exec_sponsor_engaged": exec_sponsor_engaged,
            "active_vehicles_30d": active_vehicles_30d,
            "avg_daily_logins_30d": avg_daily_logins_30d,
            "prior_30d_logins": prior_30d_logins,
            "safety_alerts_per_vehicle": safety_alerts_per_vehicle,
            "eld_compliance_rate": eld_compliance_rate,
            "api_integration_active": api_integration_active,
            "feature_adoption_score": feature_adoption_score,
            "support_tickets_30d": support_tickets_30d,
            "high_severity_tickets_30d": high_severity_tickets_30d,
            "avg_ticket_resolution_hrs": avg_ticket_resolution_hrs,
            "csat_score": csat_score,
            "churned": churned,
            "will_expand": will_expand,
        }
    )

    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(FULL_DATA_PATH, index=False)

        test_subset = df[df["snapshot_quarter"] == SNAPSHOT_QUARTERS[-1]]
        sample_df = test_subset.sample(n=min(100, len(test_subset)), random_state=seed)
        sample_df.to_csv(SAMPLE_DATA_PATH, index=False)

    return df


if __name__ == "__main__":
    dataset = generate_fleet_dataset()
    print(
        f"Generated {len(dataset)} rows | "
        f"Churn rate: {dataset['churned'].mean():.2%} | "
        f"Expansion rate: {dataset['will_expand'].mean():.2%}"
    )
