"""Account-level marginal perturbation explainer and Salesforce CS playbook router."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ml.config import RISK_TIERS
from ml.features import engineer_features, prepare_model_matrix

EXPLAINABLE_RAW_FIELDS = [
    "active_vehicles_30d",
    "avg_daily_logins_30d",
    "high_severity_tickets_30d",
    "support_tickets_30d",
    "days_to_renewal",
    "billing_overdue_days",
    "feature_adoption_score",
    "nps_score",
    "csat_score",
    "avg_ticket_resolution_hrs",
    "eld_compliance_rate",
    "exec_sponsor_engaged",
    "qbr_completed_last_90d",
    "api_integration_active",
]


def assign_risk_tier(churn_score: float) -> str:
    """Map 0-100 churn score to Critical / High / Medium / Low risk tier."""
    for tier, threshold in RISK_TIERS:
        if churn_score >= threshold:
            return tier
    return "Low"


def recommend_playbook(churn_tier: str, expansion_score: float, days_to_renewal: float) -> str:
    """Generate concrete Salesforce CS/AE next best action."""
    if churn_tier == "Critical":
        if days_to_renewal <= 60:
            return (
                "Immediate Executive Save Play: Trigger VP QBR, assign Senior TAM, "
                "and resolve open severity-1 tickets within 48h."
            )
        return (
            "Urgent Stabilization Play: Escalate to Customer Success Director, "
            "audit fleet onboarding gaps, and schedule weekly health check-ins."
        )
    if churn_tier == "High":
        return (
            "Proactive Retention Outreach: Run fleet utilization workshop, "
            "re-engage Executive Sponsor, and address billing or support friction."
        )
    if churn_tier == "Medium":
        if expansion_score >= 60.0:
            return (
                "Targeted Enablement + Cross-Sell: Clear minor support bottlenecks "
                "before pitching Fleet Safety AI module."
            )
        return (
            "Adoption Nudge: Deliver automated training playbook and schedule "
            "upcoming 30-day QBR review."
        )
    if expansion_score >= 65.0:
        return (
            "High-Propensity Expansion Opportunity: Route to AE for multi-year "
            "upsell and additional vehicle license expansion."
        )
    if expansion_score >= 40.0:
        return (
            "Growth Nurture: Share Fleet Analytics ROI benchmark report and "
            "evaluate API integration add-ons."
        )
    return "Healthy Account Cadence: Maintain standard quarterly executive check-in."


def _format_driver_message(
    field: str,
    raw_row: dict[str, Any],
    enriched_row: dict[str, Any],
    baseline_stats: dict[str, float],
    delta_pct: float,
) -> tuple[str, str, str]:
    """Return (label, message, impact_display) for a risk-increasing driver."""
    sign_str = f"+{delta_pct:.1f}% risk" if delta_pct >= 0 else f"{delta_pct:.1f}% risk"

    if field == "active_vehicles_30d":
        util = enriched_row["vehicle_utilization_rate"] * 100.0
        base_util = baseline_stats.get("vehicle_utilization_rate", 0.84) * 100.0
        return (
            "Fleet Utilization",
            f"Vehicle utilization at {util:.0f}% vs {base_util:.0f}% healthy benchmark ({sign_str})",
            sign_str,
        )
    if field == "avg_daily_logins_30d":
        mom = enriched_row["login_momentum_pct"] * 100.0
        return (
            "Portal Engagement",
            f"Daily logins shifted {mom:+.0f}% vs prior 30d ({raw_row[field]:.1f}/day, {sign_str})",
            sign_str,
        )
    if field == "high_severity_tickets_30d":
        count = int(raw_row[field])
        return (
            "Critical Support Load",
            f"{count} high-severity support ticket(s) in past 30d ({sign_str})",
            sign_str,
        )
    if field == "billing_overdue_days":
        days = int(raw_row[field])
        return (
            "Billing Friction",
            f"Invoice overdue by {days} day(s) vs 0d healthy benchmark ({sign_str})",
            sign_str,
        )
    if field == "days_to_renewal":
        days = int(raw_row[field])
        return (
            "Renewal Window",
            f"Contract renewal in {days} day(s) amplifies account exposure ({sign_str})",
            sign_str,
        )
    if field == "feature_adoption_score":
        val = float(raw_row[field])
        base = baseline_stats.get("feature_adoption_score", 74.0)
        return (
            "Feature Adoption",
            f"Product adoption score at {val:.0f}/100 vs {base:.0f} benchmark ({sign_str})",
            sign_str,
        )
    if field == "nps_score":
        val = int(raw_row[field])
        base = baseline_stats.get("nps_score", 42.0)
        return (
            "Customer Sentiment (NPS)",
            f"NPS score of {val} vs {base:.0f} healthy median ({sign_str})",
            sign_str,
        )
    if field == "csat_score":
        val = float(raw_row[field])
        base = baseline_stats.get("csat_score", 4.3)
        return (
            "Support CSAT",
            f"CSAT at {val:.2f}/5.0 vs {base:.2f} benchmark ({sign_str})",
            sign_str,
        )
    if field == "avg_ticket_resolution_hrs":
        val = float(raw_row[field])
        base = baseline_stats.get("avg_ticket_resolution_hrs", 12.0)
        return (
            "Ticket Resolution Time",
            f"Avg resolution {val:.1f}h vs {base:.1f}h SLA target ({sign_str})",
            sign_str,
        )
    if field == "exec_sponsor_engaged":
        status = "No executive sponsor engaged" if int(raw_row[field]) == 0 else "Executive sponsor engaged"
        return ("Executive Sponsorship", f"{status} ({sign_str})", sign_str)
    if field == "qbr_completed_last_90d":
        status = "No QBR completed in last 90d" if int(raw_row[field]) == 0 else "QBR completed in last 90d"
        return ("QBR Cadence", f"{status} ({sign_str})", sign_str)
    if field == "api_integration_active":
        status = "No active telematics API integration" if int(raw_row[field]) == 0 else "Active API integration"
        return ("API Stickiness", f"{status} ({sign_str})", sign_str)

    label = field.replace("_", " ").title()
    return (label, f"{label} = {raw_row[field]} ({sign_str})", sign_str)


def explain_account(
    account_dict: dict[str, Any],
    churn_model: Any,
    expansion_model: Any,
    baseline_stats: dict[str, float],
) -> dict[str, Any]:
    """Score a single account and compute marginal probability perturbation drivers."""
    base_df = pd.DataFrame([account_dict])
    enriched_df = engineer_features(base_df)
    X_actual = prepare_model_matrix(base_df)

    churn_prob = float(churn_model.predict_proba(X_actual)[0, 1])
    expansion_prob = float(expansion_model.predict_proba(X_actual)[0, 1])
    churn_score = round(churn_prob * 100.0, 2)
    expansion_score = round(expansion_prob * 100.0, 2)
    risk_tier = assign_risk_tier(churn_score)

    # Perturb each feature individually to healthy median baseline to measure marginal risk impact
    perturbed_rows: list[dict[str, Any]] = []
    perturbed_fields: list[str] = []
    for field in EXPLAINABLE_RAW_FIELDS:
        if field not in account_dict:
            continue
        mod = dict(account_dict)
        if field == "active_vehicles_30d":
            target_util = baseline_stats.get("vehicle_utilization_rate", 0.85)
            mod[field] = max(1, int(round(float(mod["contracted_vehicles"]) * target_util)))
        elif field == "avg_daily_logins_30d":
            mod[field] = max(float(mod["prior_30d_logins"]) * 1.05, baseline_stats.get(field, 18.0))
        elif field in baseline_stats:
            mod[field] = baseline_stats[field]
        else:
            continue
        perturbed_rows.append(mod)
        perturbed_fields.append(field)

    drivers: list[dict[str, Any]] = []
    if perturbed_rows:
        pert_df = pd.DataFrame(perturbed_rows)
        X_pert = prepare_model_matrix(pert_df)
        pert_probs = churn_model.predict_proba(X_pert)[:, 1]

        enriched_row = enriched_df.iloc[0].to_dict()
        impacts: list[tuple[str, float]] = []
        for field, p_base in zip(perturbed_fields, pert_probs):
            delta = (churn_prob - float(p_base)) * 100.0
            impacts.append((field, delta))

        # Prefer positive risk contributors; if healthy account, include largest magnitude signals
        positive_impacts = sorted([x for x in impacts if x[1] > 0.2], key=lambda x: x[1], reverse=True)
        selected = positive_impacts[:3]
        if len(selected) < 3:
            remaining = [x for x in sorted(impacts, key=lambda x: abs(x[1]), reverse=True) if x not in selected]
            selected.extend(remaining[: 3 - len(selected)])

        for field, delta in selected:
            label, message, impact_str = _format_driver_message(
                field, account_dict, enriched_row, baseline_stats, delta
            )
            drivers.append(
                {
                    "feature": field,
                    "label": label,
                    "impact_pct": round(delta, 2),
                    "impact_label": impact_str,
                    "description": message,
                }
            )

    action = recommend_playbook(
        churn_tier=risk_tier,
        expansion_score=expansion_score,
        days_to_renewal=float(account_dict.get("days_to_renewal", 180)),
    )

    return {
        "churn_risk_score": churn_score,
        "churn_risk_tier": risk_tier,
        "expansion_propensity": expansion_score,
        "top_risk_drivers": drivers,
        "recommended_action": action,
    }
