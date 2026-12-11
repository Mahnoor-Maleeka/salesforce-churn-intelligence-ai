# System Architecture & Engineering Design

## 1. End-to-End Closed-Loop Design

Most CRM analytics projects stop at a Jupyter notebook. This platform closes the operational loop between **Data Science inference** and **Salesforce enterprise action**:

1. **Feature Engineering (`ml/features.py`)**: Identical pure-Python/NumPy transformations run during offline training and online FastAPI scoring—eliminating training-serving skew.
2. **Temporal Validation (`ml/train.py`)**: Models are trained strictly on `2025-Q1` through `2026-Q1` (`3,000` snapshots) and evaluated on the unseen future quarter `2026-Q2` (`600` snapshots).
3. **Probability Calibration & Benchmarking**: Compares `LogisticRegression`, `RandomForest`, and isotonic-calibrated `HistGradientBoostingClassifier` across statistical (`ROC-AUC`, `PR-AUC`, `Brier Score`) and RevOps metrics (`Top-Decile Lift`, `Top-20% Churn Capture`, `ARR-at-Risk Captured`).
4. **Perturbation Explainability (`ml/explainer.py`)**: Measures exact marginal probability impact when each raw/behavioral feature is shifted to the healthy-account median benchmark, returning the top 3 human-readable risk drivers and a concrete CS/AE playbook.
5. **FastAPI Inference Microservice (`api/main.py`)**: Exposes `/predict` (sub-50ms single account scoring for LWC synchronous buttons) and `/predict/batch` (bulk scoring up to 200 accounts per callout for nightly Apex batch jobs).
6. **Salesforce Enterprise Integration (`salesforce/`)**:
   - **Named Credential (`Churn_AI_API`)**: Centralizes endpoint management without hardcoding URLs or credentials inside Apex.
   - **Bulkified Service (`AccountChurnScoringService`)**: Uses `Database.update(..., false)` and `Security.stripInaccessible(AccessType.UPDATABLE, ...)` to enforce FLS/CRUD security and partial-success resilience.
   - **Nightly Scheduler (`AccountChurnBatchScorer`)**: Implements `Database.Batchable`, `Database.AllowsCallouts`, and `Schedulable` in chunks of 50 Accounts to stay safely under Salesforce's 100-callout-per-transaction and 120s cumulative timeout limits.
   - **Lightning Web Component (`accountRiskCard`)**: Renders a native SLDS risk gauge, tier badge, expansion bar, top drivers, and one-click `Re-Score with AI`.
   - **Record-Triggered Flow (`High_Churn_Risk_Alert_Flow`)**: Triggers when `Churn_Risk_Score__c >= 75` (only on transition to meet criteria) and creates a `High`-priority `Task` assigned to the Account Owner due in 2 days.

---

## 2. Production Trade-Offs & Drift Monitoring Considerations

- **Why Temporal Splits Over Random K-Fold?** Random splits leak macro seasonality and future account trajectories into training folds. Temporal holdout guarantees the model generalizes forward in time.
- **Why Calibrated Probabilities Matter in CRM?** When a Salesforce Flow triggers at `Churn_Risk_Score__c >= 75`, a score of `75` must represent an actual ~75% probability of churn—otherwise Customer Success teams suffer alert fatigue.
- **Monitoring in Production**: Track `Last_AI_Scored_At__c` freshness, score distribution PSI (Population Stability Index) across `Churn_Risk_Score__c` deciles, and outcome feedback (`Account` renewal/churn status at `days_to_renewal = 0`) for quarterly retraining.
