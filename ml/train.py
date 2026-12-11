"""Train, calibrate, benchmark, and export Churn & Expansion ML models and charts."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.config import (
    ARTIFACTS_DIR,
    BASELINE_STATS_PATH,
    CATEGORICAL_FEATURES,
    CHURN_MODEL_PATH,
    DOCS_ASSETS_DIR,
    EXPANSION_MODEL_PATH,
    FULL_DATA_PATH,
    METRICS_PATH,
    MODEL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    MODEL_VERSION,
    RANDOM_SEED,
    TEST_QUARTERS,
    TRAIN_QUARTERS,
)
from ml.explainer import assign_risk_tier
from ml.features import engineer_features, prepare_model_matrix
from ml.generate_data import generate_fleet_dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Create ColumnTransformer handling categorical and numeric model features."""
    num_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", num_transformer, MODEL_NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def compute_business_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    arr_usd: np.ndarray,
) -> dict[str, float]:
    """Compute statistical and RevOps business metrics on the temporal holdout set."""
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    arr_sorted = arr_usd[order]

    total_positives = max(int(y_true.sum()), 1)
    base_rate = float(y_true.mean())

    n_top10 = max(int(0.10 * len(y_true)), 1)
    n_top20 = max(int(0.20 * len(y_true)), 1)

    top10_precision = float(y_sorted[:n_top10].mean())
    top_decile_lift = top10_precision / max(base_rate, 1e-6)
    top20_recall = float(y_sorted[:n_top20].sum() / total_positives)

    churned_arr_total = float(arr_usd[y_true == 1].sum())
    churned_arr_top20 = float(arr_sorted[:n_top20][y_sorted[:n_top20] == 1].sum())
    arr_capture_top20 = churned_arr_top20 / max(churned_arr_total, 1.0)

    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "top_decile_lift": round(float(top_decile_lift), 2),
        "top20_recall": round(float(top20_recall), 4),
        "top20_arr_capture": round(float(arr_capture_top20), 4),
    }


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.28, color="#64748b")


def generate_charts(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    best_model_name: str,
    best_model: Any,
    X_test: pd.DataFrame,
) -> None:
    """Create 4 portfolio-grade PNG visualizations in docs/assets/."""
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "font.size": 10,
        }
    )

    colors = {
        "LogisticRegression": "#94a3b8",
        "RandomForest": "#38bdf8",
        "CalibratedHistGBM": "#22c55e",
    }

    # 1. ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        lw = 2.6 if name == best_model_name else 1.8
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=colors[name], linewidth=lw)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, label=f"{name} (AP={ap_val:.3f})", color=colors[name], linewidth=lw)

    axes[0].plot([0, 1], [0, 1], linestyle=":", color="#64748b", label="Random Baseline")
    axes[0].set_title("Temporal Holdout ROC Curve (2026-Q2)", fontweight="bold", pad=10)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155")
    _style_axes(axes[0])

    base_rate = float(y_test.mean())
    axes[1].axhline(base_rate, linestyle=":", color="#64748b", label=f"Base Churn Rate ({base_rate:.1%})")
    axes[1].set_title("Precision-Recall Curve (2026-Q2)", fontweight="bold", pad=10)
    axes[1].set_xlabel("Recall (Captured Churners)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155")
    _style_axes(axes[1])

    fig.tight_layout()
    fig.savefig(DOCS_ASSETS_DIR / "model_evaluation.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Cumulative Gains & Calibration Reliability
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    best_probs = model_probs[best_model_name]
    order = np.argsort(-best_probs)
    y_sorted = y_test[order]
    cum_pct_accounts = np.arange(1, len(y_sorted) + 1) / len(y_sorted) * 100.0
    cum_pct_churn = np.cumsum(y_sorted) / max(y_sorted.sum(), 1) * 100.0

    axes[0].plot(cum_pct_accounts, cum_pct_churn, color="#22c55e", linewidth=2.6, label=best_model_name)
    axes[0].plot([0, 100], [0, 100], linestyle=":", color="#64748b", label="Random Outreach")
    top20_idx = max(int(0.20 * len(y_sorted)) - 1, 0)
    top20_val = cum_pct_churn[top20_idx]
    axes[0].scatter([20], [top20_val], color="#f59e0b", zorder=5, s=60)
    axes[0].annotate(
        f"Top 20% accounts\ncapture {top20_val:.1f}% of churn",
        xy=(20, top20_val),
        xytext=(34, max(top20_val - 18, 25)),
        arrowprops={"arrowstyle": "->", "color": "#f59e0b"},
        fontsize=9.5,
        fontweight="bold",
        color="#fbbf24",
    )
    axes[0].set_title("Cumulative Churn Capture (Gains Curve)", fontweight="bold", pad=10)
    axes[0].set_xlabel("% of Portfolio Contacted (Ranked by Risk)")
    axes[0].set_ylabel("% of All Churn Events Captured")
    axes[0].legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155")
    _style_axes(axes[0])

    for name, probs in model_probs.items():
        prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=8, strategy="quantile")
        lw = 2.6 if name == best_model_name else 1.7
        axes[1].plot(prob_pred, prob_true, marker="o", markersize=4.5, label=name, color=colors[name], linewidth=lw)
    axes[1].plot([0, 1], [0, 1], linestyle=":", color="#64748b", label="Perfect Calibration")
    axes[1].set_title("Probability Calibration Reliability", fontweight="bold", pad=10)
    axes[1].set_xlabel("Predicted Churn Probability")
    axes[1].set_ylabel("Observed Churn Frequency")
    axes[1].legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155")
    _style_axes(axes[1])

    fig.tight_layout()
    fig.savefig(DOCS_ASSETS_DIR / "lift_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Top 10 Permutation Feature Importance
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=8,
        random_state=RANDOM_SEED,
        scoring="roc_auc",
    )
    feat_names = np.array(MODEL_FEATURES)
    top_idx = np.argsort(perm.importances_mean)[-10:]

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    pretty_names = [f.replace("_", " ").title() for f in feat_names[top_idx]]
    ax.barh(
        pretty_names,
        perm.importances_mean[top_idx],
        xerr=perm.importances_std[top_idx],
        color="#38bdf8",
        ecolor="#94a3b8",
        capsize=3,
    )
    ax.set_title(
        f"Top 10 Churn Drivers (Permutation Importance on 2026-Q2 Holdout)",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Mean ROC-AUC Drop When Feature Permuted")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(DOCS_ASSETS_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Portfolio ARR vs Churn Risk Matrix
    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=160)
    scores = best_probs * 100.0
    tiers = [assign_risk_tier(s) for s in scores]
    tier_colors = {
        "Critical": "#ef4444",
        "High": "#f97316",
        "Medium": "#eab308",
        "Low": "#22c55e",
    }
    arr_k = test_df["arr_usd"].to_numpy() / 1000.0
    for tier in ["Low", "Medium", "High", "Critical"]:
        mask = np.array([t == tier for t in tiers])
        if mask.any():
            ax.scatter(
                scores[mask],
                arr_k[mask],
                c=tier_colors[tier],
                label=f"{tier} ({mask.sum()})",
                alpha=0.78,
                edgecolors="#0f172a",
                linewidth=0.5,
                s=48,
            )

    ax.axvline(75, linestyle="--", color="#ef4444", linewidth=1.4)
    ax.axvline(55, linestyle=":", color="#f97316", linewidth=1.2)
    critical_arr = float(test_df["arr_usd"].to_numpy()[scores >= 75].sum())
    ax.text(
        76.5,
        float(arr_k.max()) * 0.90,
        f"Critical Tier (>=75)\nARR Exposed: ${critical_arr:,.0f}",
        color="#fca5a5",
        fontsize=9.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#450a0a", "edgecolor": "#ef4444", "alpha": 0.85},
    )
    ax.set_title("Salesforce Account Risk Matrix (2026-Q2 Portfolio)", fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Churn Risk Score (0-100)")
    ax.set_ylabel("Annual Recurring Revenue ($K USD)")
    ax.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(DOCS_ASSETS_DIR / "arr_risk_matrix.png", bbox_inches="tight")
    plt.close(fig)


def run_training() -> dict[str, Any]:
    """Execute end-to-end data generation, temporal training, evaluation, and export."""
    df = generate_fleet_dataset(save=True)

    enriched_df = engineer_features(df)
    train_mask = enriched_df["snapshot_quarter"].isin(TRAIN_QUARTERS)
    test_mask = enriched_df["snapshot_quarter"].isin(TEST_QUARTERS)

    train_df = enriched_df[train_mask].reset_index(drop=True)
    test_df = enriched_df[test_mask].reset_index(drop=True)

    X_train = prepare_model_matrix(train_df)
    y_train_churn = train_df["churned"].to_numpy(dtype=int)
    y_train_expand = train_df["will_expand"].to_numpy(dtype=int)

    X_test = prepare_model_matrix(test_df)
    y_test_churn = test_df["churned"].to_numpy(dtype=int)
    y_test_expand = test_df["will_expand"].to_numpy(dtype=int)
    arr_test = test_df["arr_usd"].to_numpy(dtype=float)

    candidates: dict[str, Any] = {
        "LogisticRegression": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=1500, random_state=RANDOM_SEED)),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=180,
                        max_depth=10,
                        min_samples_leaf=8,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "CalibratedHistGBM": CalibratedClassifierCV(
            estimator=Pipeline(
                steps=[
                    ("prep", build_preprocessor(scale_numeric=False)),
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            max_iter=160,
                            learning_rate=0.06,
                            max_leaf_nodes=25,
                            min_samples_leaf=20,
                            l2_regularization=1.5,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            method="isotonic",
            cv=3,
        ),
    }

    benchmark_results: dict[str, dict[str, float]] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train_churn)
        probs = model.predict_proba(X_test)[:, 1]
        test_probs[name] = probs
        benchmark_results[name] = compute_business_metrics(y_test_churn, probs, arr_test)

    # Select best model prioritizing ROC-AUC and calibration
    best_model_name = max(benchmark_results, key=lambda k: benchmark_results[k]["roc_auc"])
    best_churn_model = candidates[best_model_name]

    # Train Expansion Propensity model
    expansion_model = CalibratedClassifierCV(
        estimator=Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        learning_rate=0.06,
                        max_leaf_nodes=25,
                        min_samples_leaf=20,
                        l2_regularization=1.5,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        method="isotonic",
        cv=3,
    )
    expansion_model.fit(X_train, y_train_expand)
    exp_probs = expansion_model.predict_proba(X_test)[:, 1]
    expansion_metrics = compute_business_metrics(y_test_expand, exp_probs, arr_test)

    # Healthy-account median baselines for explainability perturbations
    healthy_train = train_df[train_df["churned"] == 0]
    baseline_fields = [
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
        "vehicle_utilization_rate",
    ]
    baseline_stats = {
        field: round(float(healthy_train[field].median()), 4) for field in baseline_fields
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_churn_model, CHURN_MODEL_PATH, compress=3)
    joblib.dump(expansion_model, EXPANSION_MODEL_PATH, compress=3)
    with open(BASELINE_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(baseline_stats, f, indent=2)

    best_probs = test_probs[best_model_name]
    critical_mask = (best_probs * 100.0) >= 75.0
    high_or_crit_mask = (best_probs * 100.0) >= 55.0

    metrics_payload: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "selected_churn_model": best_model_name,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_quarters": TRAIN_QUARTERS,
        "test_quarters": TEST_QUARTERS,
        "test_churn_rate": round(float(y_test_churn.mean()), 4),
        "test_expansion_rate": round(float(y_test_expand.mean()), 4),
        "churn_benchmarks": benchmark_results,
        "expansion_model_metrics": expansion_metrics,
        "portfolio_summary_2026_q2": {
            "total_arr_usd": round(float(arr_test.sum()), 2),
            "critical_accounts_count": int(critical_mask.sum()),
            "critical_arr_at_risk_usd": round(float(arr_test[critical_mask].sum()), 2),
            "high_or_critical_arr_usd": round(float(arr_test[high_or_crit_mask].sum()), 2),
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    generate_charts(
        test_df=test_df,
        y_test=y_test_churn,
        model_probs=test_probs,
        best_model_name=best_model_name,
        best_model=best_churn_model,
        X_test=X_test,
    )

    return metrics_payload


if __name__ == "__main__":
    results = run_training()
    print(json.dumps(results, indent=2))
