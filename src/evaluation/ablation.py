"""
US-010: Ablation study — remove one feature group at a time and measure
accuracy + log loss drop vs the full feature set.

Feature groups:
  1. form      — home_form_* + away_form_*
  2. h2h        — h2h_*
  3. odds       — odds_*
  4. context    — is_home_advantage, days_rest_*
  full          — all features (baseline)
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import log_loss, accuracy_score

log = logging.getLogger(__name__)

RESULTS_DIR = Path("results/ablation")
META_COLS = ["match_id", "date", "season", "home", "away"]
TEST_SEASON = "2025/26"

FEATURE_GROUPS = {
    "form":    lambda cols: [c for c in cols if "form" in c],
    "h2h":     lambda cols: [c for c in cols if c.startswith("h2h")],
    "odds":    lambda cols: [c for c in cols if c.startswith("odds")],
    "context": lambda cols: [c for c in cols if c in ("is_home_advantage", "days_rest_home", "days_rest_away")],
}


def train_eval(X_train, y_train, X_test, y_test) -> dict:
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)
    preds = probs.argmax(axis=1)
    return {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "log_loss": round(log_loss(y_test, probs), 4),
    }


def run_ablation(
    features_path: Path = Path("data/processed/features.csv"),
    labels_path: Path = Path("data/processed/labels.csv"),
    output_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_csv(features_path, parse_dates=["date"])
    labels_df = pd.read_csv(labels_path, parse_dates=["date"])

    feat_cols = [c for c in features_df.columns if c not in META_COLS]
    X_all = features_df[feat_cols].values.astype(np.float32)
    y = labels_df["label"].values.astype(np.int64)

    train_mask = (labels_df["season"] != TEST_SEASON).values
    test_mask = (labels_df["season"] == TEST_SEASON).values
    y_train, y_test = y[train_mask], y[test_mask]

    rows = []

    # Full model (baseline)
    log.info("Running ablation: full features")
    X_train_full = X_all[train_mask]
    X_test_full = X_all[test_mask]
    full_result = train_eval(X_train_full, y_train, X_test_full, y_test)
    rows.append({"ablation": "full (all features)", "n_features": len(feat_cols), **full_result})
    log.info(f"  full: acc={full_result['accuracy']:.4f}, ll={full_result['log_loss']:.4f}")

    # Remove one group at a time
    for group_name, group_fn in FEATURE_GROUPS.items():
        group_cols = group_fn(feat_cols)
        remaining = [c for c in feat_cols if c not in group_cols]
        remaining_idx = [feat_cols.index(c) for c in remaining]

        log.info(f"Running ablation: remove '{group_name}' ({len(group_cols)} features removed)")
        X_train_abl = X_all[train_mask][:, remaining_idx]
        X_test_abl = X_all[test_mask][:, remaining_idx]

        result = train_eval(X_train_abl, y_train, X_test_abl, y_test)
        acc_drop = round(full_result["accuracy"] - result["accuracy"], 4)
        ll_increase = round(result["log_loss"] - full_result["log_loss"], 4)

        rows.append({
            "ablation": f"remove {group_name}",
            "n_features": len(remaining),
            **result,
            "acc_drop": acc_drop,
            "ll_increase": ll_increase,
        })
        log.info(f"  remove {group_name}: acc={result['accuracy']:.4f} (Δ={acc_drop:+.4f}), "
                 f"ll={result['log_loss']:.4f} (Δ={ll_increase:+.4f})")

    # Each group alone
    for group_name, group_fn in FEATURE_GROUPS.items():
        group_cols = group_fn(feat_cols)
        group_idx = [feat_cols.index(c) for c in group_cols]
        if not group_idx:
            continue

        log.info(f"Running ablation: only '{group_name}' ({len(group_cols)} features)")
        X_train_abl = X_all[train_mask][:, group_idx]
        X_test_abl = X_all[test_mask][:, group_idx]

        result = train_eval(X_train_abl, y_train, X_test_abl, y_test)
        rows.append({
            "ablation": f"only {group_name}",
            "n_features": len(group_cols),
            **result,
        })
        log.info(f"  only {group_name}: acc={result['accuracy']:.4f}, ll={result['log_loss']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "ablation_results.csv", index=False)

    report_lines = [
        "# Ablation Study Report — EPL Match Predictor",
        "",
        f"**Test set:** {TEST_SEASON} season | **Model:** Logistic Regression",
        "",
        "## Remove One Group at a Time",
        "",
        df[df["ablation"].str.startswith("full") | df["ablation"].str.startswith("remove")].to_string(index=False),
        "",
        "## Each Group in Isolation",
        "",
        df[df["ablation"].str.startswith("only")].to_string(index=False),
        "",
        "## Feature Group Definitions",
        "",
        "| Group | Features |",
        "|-------|----------|",
    ]
    for g, fn in FEATURE_GROUPS.items():
        cols = fn(feat_cols)
        report_lines.append(f"| {g} | {', '.join(cols[:4])}{'...' if len(cols) > 4 else ''} ({len(cols)} total) |")

    (output_dir / "ablation_report.md").write_text("\n".join(report_lines))
    log.info(f"Ablation report saved → {output_dir / 'ablation_report.md'}")

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_ablation()
