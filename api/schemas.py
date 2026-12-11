"""Pydantic v2 request and response contracts for Salesforce and Dashboard callers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AccountFeaturesInput(BaseModel):
    account_id: str = Field(default="001SF000001", description="Salesforce 18-char Account Id")
    account_name: str = Field(default="Apex Freight Logistics", description="Account Name")
    segment: Literal["Enterprise", "Mid-Market", "SMB"] = "Mid-Market"
    industry: Literal["Logistics", "Construction", "Field Services", "Energy", "Distribution"] = (
        "Logistics"
    )
    arr_usd: float = Field(default=48000.0, ge=0.0)
    contracted_vehicles: int = Field(default=80, ge=1)
    tenure_months: int = Field(default=18, ge=0)
    days_to_renewal: int = Field(default=45, ge=0)
    billing_overdue_days: int = Field(default=0, ge=0)
    nps_score: int = Field(default=15, ge=-100, le=100)
    qbr_completed_last_90d: int = Field(default=1, ge=0, le=1)
    exec_sponsor_engaged: int = Field(default=1, ge=0, le=1)
    active_vehicles_30d: int = Field(default=68, ge=0)
    avg_daily_logins_30d: float = Field(default=22.0, ge=0.0)
    prior_30d_logins: float = Field(default=24.0, ge=0.0)
    safety_alerts_per_vehicle: float = Field(default=1.8, ge=0.0)
    eld_compliance_rate: float = Field(default=94.0, ge=0.0, le=100.0)
    api_integration_active: int = Field(default=1, ge=0, le=1)
    feature_adoption_score: float = Field(default=72.0, ge=0.0, le=100.0)
    support_tickets_30d: int = Field(default=2, ge=0)
    high_severity_tickets_30d: int = Field(default=0, ge=0)
    avg_ticket_resolution_hrs: float = Field(default=12.0, ge=0.0)
    csat_score: float = Field(default=4.2, ge=1.0, le=5.0)


class RiskDriver(BaseModel):
    feature: str
    label: str
    impact_pct: float
    impact_label: str
    description: str


class AccountPredictionResponse(BaseModel):
    account_id: str
    account_name: str
    arr_usd: float
    churn_risk_score: float
    churn_risk_tier: Literal["Critical", "High", "Medium", "Low"]
    expansion_propensity: float
    top_risk_drivers: list[RiskDriver]
    top_risk_drivers_text: str
    recommended_action: str
    model_version: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    accounts: list[AccountFeaturesInput] = Field(..., min_length=1, max_length=200)


class BatchSummary(BaseModel):
    total_scored: int
    critical_count: int
    high_count: int
    total_arr_at_risk_usd: float
    avg_churn_score: float


class BatchPredictionResponse(BaseModel):
    predictions: list[AccountPredictionResponse]
    summary: BatchSummary
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    model_version: str
