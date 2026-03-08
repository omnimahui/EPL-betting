"""
US-009: Model evaluation — accuracy, log loss, Brier score, ROC-AUC,
calibration curves, and comparison table across all models.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, log_loss, brier_score_loss,
    roc_auc_score,
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import label_binarize

log = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
TEST_SEASON = "2025/26"
OUTCOME_NAMES = ["Home Win", "Draw", "Away Win"]


def brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Multi-class Brier score: mean squared error of probability vectors."""
    n_classes = probs.shape[1]
    y_oh = label_binarize(y_true, classes=list(range(n_classes)))
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def roc_auc_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    """One-vs-rest macro ROC-AUC."""
    try:
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def evaluate_model(y_true: np.ndarray, probs: np.ndarray, name: str) -> dict:
    preds = probs.argmax(axis=1)
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_true, preds), 4),
        "log_loss": round(log_loss(y_true, probs), 4),
        "brier_score": round(brier_multiclass(y_true, probs), 4),
        "roc_auc_ovr": round(roc_auc_multiclass(y_true, probs), 4),
    }


def plot_calibration(y_true: np.ndarray, models: dict[str, np.ndarray], output_path: Path):
    """
    Plot calibration curves (reliability diagrams) for each model.
    One curve per model per class, averaged across the 3 outcome classes.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Calibration Curves — EPL Match Prediction", fontsize=13)

    for cls_idx, cls_name in enumerate(OUTCOME_NAMES):
        ax = axes[cls_idx]
        y_bin = (y_true == cls_idx).astype(int)

        for model_name, probs in models.items():
            p_cls = probs[:, cls_idx]
            try:
                prob_true, prob_pred = calibration_curve(y_bin, p_cls, n_bins=10)
                ax.plot(prob_pred, prob_true, marker="o", label=model_name, linewidth=1.5)
            except Exception:
                pass

        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect")
        ax.set_title(cls_name)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Calibration plot saved → {output_path}")


def generate_report(
    y_true: np.ndarray,
    models: dict[str, np.ndarray],
    output_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [evaluate_model(y_true, probs, name) for name, probs in models.items()]
    df = pd.DataFrame(rows).set_index("model")
    df = df.sort_values("log_loss")

    # Print table
    log.info("\n" + "=" * 55)
    log.info("MODEL COMPARISON (holdout: 2024/25 season)")
    log.info("=" * 55)
    log.info(df.to_string())
    log.info("=" * 55)

    # Save
    df.to_csv(output_dir / "evaluation_report.csv")

    report_lines = [
        "# Evaluation Report — EPL Match Predictor",
        "",
        f"**Holdout test set:** {TEST_SEASON} ({len(y_true)} matches)",
        "",
        "## Model Comparison",
        "",
        df.to_csv(sep="|").replace("\n", "\n|").strip("|"),
        "",
        "## Label Distribution (test set)",
        "",
        f"- Home Win: {(y_true == 0).sum()} ({(y_true == 0).mean()*100:.1f}%)",
        f"- Draw:     {(y_true == 1).sum()} ({(y_true == 1).mean()*100:.1f}%)",
        f"- Away Win: {(y_true == 2).sum()} ({(y_true == 2).mean()*100:.1f}%)",
    ]
    (output_dir / "evaluation_report.md").write_text("\n".join(report_lines))
    log.info(f"Report saved → {output_dir / 'evaluation_report.md'}")

    # Calibration plot
    plot_calibration(y_true, models, output_dir / "calibration_curves.png")

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    labels_df = pd.read_csv("data/processed/labels.csv")
    y_test = labels_df[labels_df["season"] == TEST_SEASON]["label"].values

    models = {}
    if Path("results/baselines/lr_probs.npy").exists():
        models["Logistic Regression"] = np.load("results/baselines/lr_probs.npy")
    if Path("results/baselines/elo_probs.npy").exists():
        models["Elo"] = np.load("results/baselines/elo_probs.npy")
    if Path("logs/rl_test_probs.npy").exists():
        models["RL (PPO)"] = np.load("logs/rl_test_probs.npy")

    if models:
        generate_report(y_test, models)
    else:
        log.warning("No model predictions found. Run train.py and src/models/baselines.py first.")
