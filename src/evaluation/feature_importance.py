"""
US-011: Feature importance via permutation importance.

SHAP on logistic regression is straightforward (linear model),
but permutation importance is model-agnostic and works for any model.
We use permutation importance on the logistic regression baseline
(the best-performing model) and save ranked results + plot.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

log = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
META_COLS = ["match_id", "date", "season", "home", "away"]
TEST_SEASON = "2025/26"
TOP_N = 20


def run_feature_importance(
    features_path: Path = Path("data/processed/features.csv"),
    labels_path: Path = Path("data/processed/labels.csv"),
    output_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_csv(features_path, parse_dates=["date"])
    labels_df = pd.read_csv(labels_path, parse_dates=["date"])

    feat_cols = [c for c in features_df.columns if c not in META_COLS]
    X = features_df[feat_cols].values.astype(np.float32)
    y = labels_df["label"].values.astype(np.int64)

    train_mask = (labels_df["season"] != TEST_SEASON).values
    test_mask = (labels_df["season"] == TEST_SEASON).values

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    log.info("Training logistic regression for feature importance...")
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)),
    ])
    pipe.fit(X_train, y_train)

    log.info("Computing permutation importance on test set (n_repeats=20)...")
    result = permutation_importance(
        pipe, X_test, y_test,
        n_repeats=20,
        random_state=42,
        scoring="neg_log_loss",
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "feature": feat_cols,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)
    log.info(f"Feature importance saved → {output_dir / 'feature_importance.csv'}")

    # Plot top N
    top = importance_df.head(TOP_N)
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = []
    group_colors = {
        "form": "#2196F3",   # blue
        "h2h": "#4CAF50",    # green
        "odds": "#FF9800",   # orange
        "days": "#9C27B0",   # purple
        "is_home": "#F44336",# red
    }
    for feat in top["feature"]:
        if "form" in feat:
            colors.append(group_colors["form"])
        elif "h2h" in feat:
            colors.append(group_colors["h2h"])
        elif "odds" in feat:
            colors.append(group_colors["odds"])
        elif "days" in feat:
            colors.append(group_colors["days"])
        else:
            colors.append(group_colors["is_home"])

    bars = ax.barh(
        top["feature"][::-1],
        top["importance_mean"][::-1],
        xerr=top["importance_std"][::-1],
        color=colors[::-1],
        alpha=0.85,
        capsize=3,
    )
    ax.set_xlabel("Permutation Importance (↑ = more important)\n(neg log loss drop when feature is shuffled)")
    ax.set_title(f"Top {TOP_N} Features by Permutation Importance\nLogistic Regression — EPL Match Prediction")
    ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(True, axis="x", alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=group_colors["form"], label="Form features"),
        Patch(facecolor=group_colors["h2h"], label="H2H features"),
        Patch(facecolor=group_colors["odds"], label="Odds features"),
        Patch(facecolor=group_colors["days"], label="Context features"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    plot_path = output_dir / "feature_importance.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Feature importance plot saved → {plot_path}")

    # Write report
    report = [
        "# Feature Importance Report — EPL Match Predictor",
        "",
        "**Method:** Permutation importance (n_repeats=20) on logistic regression, scoring=neg_log_loss",
        f"**Test set:** {TEST_SEASON}",
        "",
        f"## Top {TOP_N} Features",
        "",
        importance_df.head(TOP_N).to_string(index=False),
        "",
        "## Summary by Group",
        "",
    ]
    for group in ["odds", "form", "h2h", "context"]:
        mask = importance_df["feature"].str.contains(
            "odds" if group == "odds" else
            "form" if group == "form" else
            "h2h" if group == "h2h" else
            "days|home_adv"
        )
        group_imp = importance_df[mask]["importance_mean"].sum()
        report.append(f"- **{group}**: total importance = {group_imp:.4f}")

    (output_dir / "feature_importance_report.md").write_text("\n".join(report))
    log.info(f"Feature importance report → {output_dir / 'feature_importance_report.md'}")

    log.info(f"\nTop 10 features:")
    for _, row in importance_df.head(10).iterrows():
        log.info(f"  {row['feature']:40s}  {row['importance_mean']:+.4f} ± {row['importance_std']:.4f}")

    return importance_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_feature_importance()
