# Salesforce Fleet Churn & Expansion Intelligence Engine

[![CI](https://github.com/Mahnoor-Maleeka/salesforce-churn-intelligence-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Mahnoor-Maleeka/salesforce-churn-intelligence-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688?logo=fastapi&logoColor=white)
![Salesforce DX](https://img.shields.io/badge/Salesforce%20DX-Apex%20%7C%20LWC%20%7C%20Flow-00A1E0?logo=salesforce&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end **Salesforce + Machine Learning** enterprise platform that predicts **90-day customer churn risk** and **account expansion propensity** for B2B Fleet & SaaS portfolios, explains the top 3 risk drivers per account, and automates Customer Success intervention directly inside Salesforce.

Designed to mirror production RevOps + Data Science architectures at high-velocity SaaS, financial intelligence, and enterprise consulting organizations (**Motive**, **S&P Global**, **10Pearls**).

---

## Business Problem

B2B SaaS and fleet telematics teams often discover customer churn too late—after vehicles go offline, support escalations pile up, or renewal dates pass. Static rule-based CRM health scores miss non-linear interactions (such as *utilization drops coinciding with an upcoming renewal window*), while standalone ML notebooks never reach the Account Owner's daily workflow.

**This system closes the loop:**
1. **Predicts** calibrated Churn Risk (`0–100`) and Expansion Propensity (`0–100`) via a FastAPI microservice.
2. **Explains** the exact top 3 risk drivers per Account using marginal perturbation against healthy-account benchmarks.
3. **Acts inside Salesforce** via a Lightning Web Component (`accountRiskCard`), nightly bulkified Apex batch scoring (`AccountChurnBatchScorer`), and a Record-Triggered Flow (`High_Churn_Risk_Alert_Flow`) that creates High-Priority CS save tasks whenever risk reaches Critical (`>= 75`).

---

## End-to-End Architecture

```mermaid
flowchart LR
    A["Fleet Telematics & CRM Signals<br/>(Utilization, Logins, Tickets, ARR, NPS)"] --> B["Feature Engineering<br/>(ml/features.py)"]
    B --> C["Calibrated ML Models<br/>(Churn & Expansion)"]
    C --> D["Perturbation Explainer<br/>& Playbook Router"]
    D --> E["FastAPI Microservice<br/>(/predict & /predict/batch)"]
    E <-->|"Named Credential<br/>(callout:Churn_AI_API)"| F["Salesforce Apex<br/>Scoring Service & Batch Job"]
    F --> G["Account Custom Fields<br/>(Churn_Risk_Score__c, Tier, Drivers)"]
    G --> H["LWC Account Risk Card<br/>(Re-Score with AI)"]
    G -->|"Score >= 75"| I["Record-Triggered Flow<br/>(High-Priority CS Task)"]
    E --> J["Interactive RevOps<br/>Scoring Dashboard (/dashboard)"]
```

---

## Temporal Evaluation & Business Impact (`2026-Q2` Holdout)

To prevent future data leakage, all models are trained strictly on `2025-Q1` through `2026-Q1` (`3,000` snapshots) and evaluated on the unseen future quarter `2026-Q2` (`600` snapshots, `24.33%` base churn rate, `$41.14M` total portfolio ARR).

### Churn Prediction Benchmark

| Model | ROC-AUC | PR-AUC | Brier Score | Top-Decile Lift | Top-20% Churn Capture | Top-20% ARR Capture |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression (Selected)** | **0.9335** | 0.8441 | **0.0813** | 3.77x | **69.18%** | **73.21%** |
| RandomForest | 0.9316 | **0.8567** | 0.0850 | **3.90x** | **69.18%** | 68.77% |
| CalibratedHistGBM | 0.9254 | 0.8328 | 0.0849 | 3.84x | 67.81% | 69.07% |

- **Expansion Propensity Model (`CalibratedHistGBM`):** `0.8631 ROC-AUC`, `0.6528 PR-AUC`, `0.1277 Brier Score`, `2.90x Top-Decile Lift`, `54.61% Top-20% ARR Capture`.
- **Portfolio Risk Triage (`2026-Q2`):** Identified **80 Critical-tier accounts** representing **`$4,733,655.92` in Critical ARR** (`$7,238,520.41` across High + Critical tiers).

---

## Visual Model Diagnostics

### 1. ROC & Precision-Recall Curves (Temporal Holdout)
![ROC and Precision-Recall Curves](docs/assets/model_evaluation.png)

### 2. Cumulative Churn Capture (Gains) & Probability Calibration
![Cumulative Gains and Calibration](docs/assets/lift_and_calibration.png)

### 3. Top 10 Churn Drivers (Permutation Importance) & ARR Risk Matrix
![Top 10 Permutation Importance](docs/assets/feature_importance.png)
![Portfolio ARR Risk Matrix](docs/assets/arr_risk_matrix.png)

---

## Salesforce Enterprise Package (`salesforce/`)

The `salesforce/` directory is a complete **Salesforce DX (API v62.0)** deployable metadata package:

- **Custom Account Fields:** `Churn_Risk_Score__c`, `Churn_Risk_Tier__c`, `Expansion_Propensity__c`, `Top_Risk_Drivers__c`, `Recommended_Action__c`, `Last_AI_Scored_At__c`.
- **Named Credential:** `Churn_AI_API` (`callout:Churn_AI_API`) with zero hardcoded secrets.
- **Bulkified Apex Client (`AccountChurnScoringService.cls`):** Supports synchronous single-account scoring (`/predict`) and bulk scoring (`/predict/batch`) with `Security.stripInaccessible` FLS enforcement and `Database.update(..., false)`.
- **Nightly Scheduler (`AccountChurnBatchScorer.cls`):** `Database.Batchable` + `Database.AllowsCallouts` + `Schedulable` scoring active Accounts in chunks of `50` to respect Salesforce governor limits.
- **Apex Unit Tests (`AccountChurnScoringServiceTest.cls`):** Full `HttpCalloutMock` test coverage for single rescoring, batch execution, LWC controller, and HTTP error handling.
- **Lightning Web Component (`accountRiskCard`):** SLDS-styled Account record card displaying Churn Score gauge, Risk Tier badge, Expansion bar, Top 3 Drivers, Playbook Action, and a **Re-Score with AI** button.
- **Record-Triggered Flow (`High_Churn_Risk_Alert_Flow`):** Automatically creates a High-Priority `Task` for the Account Owner (due `TODAY() + 2`) when an Account enters the Critical risk tier (`>= 75`).

---

## Quickstart

### 1. Run Locally (ML Pipeline + FastAPI + Live Interactive Dashboard)
```bash
git clone https://github.com/Mahnoor-Maleeka/salesforce-churn-intelligence-ai.git
cd salesforce-churn-intelligence-ai

python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Train models, evaluate temporal holdout, and regenerate charts
python -m ml.train

# Run automated test suite
pytest -v

# Launch API + Interactive RevOps Scoring Sandbox
uvicorn api.main:app --reload --port 8000
```
Open **`http://localhost:8000/dashboard`** for the live interactive sandbox & portfolio risk table, or **`http://localhost:8000/docs`** for Swagger OpenAPI docs.

### 2. Run with Docker
```bash
docker build -t salesforce-churn-ai .
docker run -p 8000:8000 salesforce-churn-ai
```

### 3. Deploy to Salesforce Org
```bash
cd salesforce
sf org login web --alias dev-org
sf project deploy start --target-org dev-org
sf apex run test --tests AccountChurnScoringServiceTest --target-org dev-org --result-format human
```
Update the `Churn_AI_API` Named Credential endpoint in Setup to your deployed FastAPI URL (e.g., via `render.yaml`), then add **AI Churn & Expansion Risk Card** (`accountRiskCard`) to your Account Lightning Record Page.

---

## Repository Structure

```text
├── api/                         # FastAPI microservice, Pydantic schemas & live HTML dashboard
│   ├── static/dashboard.html    # Interactive Account Scoring Sandbox & portfolio table
│   ├── main.py                  # /health, /predict, /predict/batch, /model/metrics, /dashboard
│   └── schemas.py               # Strict Pydantic v2 contracts
├── artifacts/                   # Trained joblib models, baseline stats & metrics.json
├── data/                        # Synthetic fleet & CRM dataset + 100-row sample
├── docs/
│   ├── assets/                  # Evaluation, calibration, importance & ARR matrix PNGs
│   ├── ARCHITECTURE.md          # System design & production trade-offs
│   └── LINKEDIN_POST_KIT.md     # 3-post LinkedIn launch & demo video script
├── ml/
│   ├── config.py                # Feature schemas, temporal splits & risk thresholds
│   ├── generate_data.py         # Correlated B2B Fleet SaaS & CRM dataset generator
│   ├── features.py              # Shared training/serving feature engineering
│   ├── explainer.py             # Marginal perturbation explainer & CS playbook router
│   └── train.py                 # Temporal training, calibration, benchmarking & charts
├── salesforce/                  # Salesforce DX project (API v62.0)
│   └── force-app/main/default/
│       ├── classes/             # Apex service, batch scorer, LWC controller & mock tests
│       ├── flows/               # High_Churn_Risk_Alert_Flow
│       ├── lwc/accountRiskCard/ # Lightning Web Component
│       ├── namedCredentials/    # Churn_AI_API
│       └── objects/Account/     # 6 custom AI risk & expansion fields
├── tests/                       # Pytest suite (ML pipeline, explainer & FastAPI endpoints)
├── Dockerfile
├── render.yaml
└── requirements.txt
```

---

## Portfolio & Collaboration

Built by **[Mahnoor-Maleeka](https://github.com/Mahnoor-Maleeka)**. See [`docs/LINKEDIN_POST_KIT.md`](docs/LINKEDIN_POST_KIT.md) for a ready-to-use 3-post LinkedIn series and 60-second demo script.
