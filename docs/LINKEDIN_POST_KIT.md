# LinkedIn 3-Post Launch Kit (Motive, S&P Global & 10Pearls)

Use this 3-part "Build in Public" series to showcase the project to recruiters, RevOps leaders, Data Science managers, and Salesforce Architects. If you are collaborating as a **Salesforce + Data Science duo**, tag each other and split who posts which perspective!

---

## Post 1: The Architecture & Business Problem
**Target audience:** Hiring Managers at Motive, S&P Global, 10Pearls, and RevOps/AI leaders

> Most ML churn projects die inside a Jupyter notebook.
>
> In real B2B SaaS and fleet operations, a model only creates revenue impact when its predictions show up **inside Salesforce**—with explainable reasons and automated workflows attached.
>
> That's why I built the **Salesforce Fleet Churn & Expansion Intelligence Engine**—an end-to-end closed-loop platform connecting Python ML directly to Salesforce CRM:
>
> - **Data Science Layer:** Trained on 3,600 quarterly fleet + CRM snapshots using a **strict temporal holdout split** (train on 2025-Q1–2026-Q1, test on 2026-Q2) to prevent future leakage.
> - **Dual Predictions:** Scores both **90-day Churn Risk** (`0.9335 ROC-AUC`, `3.77x top-decile lift`, `69.2% churn captured in top 20%`) and **Expansion Propensity** (`0.8631 ROC-AUC`).
> - **Explainable Drivers:** Computes marginal probability impact vs. healthy benchmarks so reps see *why* an account is at risk (e.g., vehicle utilization drop + overdue billing + high-severity tickets).
> - **Salesforce Enterprise Layer:** Bulkified Apex REST client via Named Credentials, nightly `Batchable/Schedulable` job, SLDS Lightning Web Component (`accountRiskCard`), and a Record-Triggered Flow that auto-creates High-Priority CS save tasks when risk >= 75%.
>
> Code, architecture diagrams, interactive dashboard, and Salesforce DX metadata are all open-sourced here:
> https://github.com/Mahnoor-Maleeka/salesforce-churn-intelligence-ai
>
> #Salesforce #DataScience #MachineLearning #RevOps #Apex #LWC #FastAPI #CustomerSuccess #MLOps

---

## Post 2: 60-Second Live Demo Script (Video Post)
**Tip:** Screen-record the local Interactive Dashboard (`http://localhost:8000/dashboard`) or your Salesforce Developer Org Account page with the LWC card. **Video demos get 5–10x more recruiter reach.**

**On-screen walkthrough (60 seconds):**
1. **0:00–0:15 (Hook):** Open the Dashboard (`http://localhost:8000/dashboard`) showing 600 holdout accounts, `0.9335 ROC-AUC`, and `$7.2M+` High/Critical ARR flagged.
2. **0:15–0:35 (Live Scoring):** Drag the **Active Vehicles** slider down from 85 to 38 and bump **High-Severity Tickets** to 3. Watch the Churn Risk Score jump past `75% (Critical)` in milliseconds, updating the **Top 3 Explainable Risk Drivers** and switching the **Recommended Playbook** to *Immediate Executive Save Play*.
3. **0:35–0:55 (Salesforce Integration):** Show `AccountChurnScoringService.cls` (Named Credential + `Security.stripInaccessible`), `accountRiskCard` LWC, and `High_Churn_Risk_Alert_Flow` that automatically creates the CS Owner Task.
4. **0:55–1:00 (CTA):** Link the GitHub repo in the first comment!

**Caption:**
> What happens in the 30 seconds after a fleet customer's active vehicles drop 50% and 3 severity-1 tickets hit support?
>
> Here is a 60-second walkthrough of how our **FastAPI ML engine + Salesforce LWC/Flow** catches the risk early, explains the top 3 drivers, and routes an executive save task automatically.
>
> Full repo + interactive sandbox in the comments.
>
> #SalesforceDeveloper #MachineLearning #PortfolioProject #B2BSaaS #FleetTech #AIinCRM

---

## Post 3: Engineering Rigor & Business Metrics (For Senior DS / Architect Screenings)
> 3 engineering lessons from building a production-style Salesforce + ML integration:
>
> 1. **Optimize for Calibration & Capture Rate, not just Accuracy:** With 24% churn, a lazy model gets 76% accuracy. On our `2026-Q2` temporal holdout, ranking accounts by calibrated probability captured **69.2% of all churners** and **73.2% of churned ARR** within the top 20% of accounts (`0.0813 Brier Score`).
> 2. **Respect Salesforce Governor Limits by Design:** Calling an ML endpoint per record inside a trigger hits the 100-callout limit fast. We built a `/predict/batch` endpoint and a `Database.Batchable` Apex job chunked at 50 accounts per callout, keeping latency and heap usage predictable.
> 3. **Reps Don't Trust Black-Box Scores:** Instead of displaying a bare number like `82%`, marginal perturbation vs. healthy-account medians translates model math into actionable CRM context (`"Vehicle utilization at 41% vs 84% healthy benchmark"`).
>
> Check out the full implementation & test suite (Python + Pytest + Apex `HttpCalloutMock`):
> https://github.com/Mahnoor-Maleeka/salesforce-churn-intelligence-ai
>
> #DataScience #SalesforceArchitect #MLOps #Python #FastAPI #EnterpriseAI
