from pathlib import Path  # Cross-platform file path handling
import joblib  # Load Stage 4 model artifact and save final production bundle
import matplotlib.pyplot as plt  # Generate PR curve and Confusion Matrix plots
import numpy as np  # Vectorized threshold search and array math
from sklearn.metrics import (  # Evaluation metrics and curve utilities
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.preprocess import load_clean_data, split_data  # Exact same data loader and 70/15/15 split

MAX_FALSE_ALARM_RATE = 0.02  # Business constraint: at most 2.0% false alarms on healthy machines


def select_optimal_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = MAX_FALSE_ALARM_RATE
) -> tuple[float, dict[str, float]]:
    """Find the probability threshold on Validation that maximizes Recall within max_fpr."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)  # All sweep points
    # Align arrays (precision_recall_curve appends a final 1.0/0.0 point with no threshold)
    precisions = precisions[:-1]
    recalls = recalls[:-1]

    best_threshold = 0.50  # Fallback default if no threshold satisfies constraint
    best_recall = -1.0
    best_stats: dict[str, float] = {}

    neg_total = float((y_true == 0).sum())  # Total healthy machines in validation set

    for thresh, prec, rec in zip(thresholds, precisions, recalls):
        y_pred = (y_prob >= thresh).astype(int)  # Binary predictions at candidate threshold
        fp = float(((y_pred == 1) & (y_true == 0)).sum())  # False alarms on healthy machines
        fpr = fp / neg_total  # False Positive Rate (False Alarm Rate)

        # Pick threshold with highest Recall inside our False Alarm budget (tie-break by higher Precision)
        if fpr <= max_fpr:
            if (rec > best_recall) or (
                np.isclose(rec, best_recall) and prec > best_stats.get("precision", 0.0)
            ):
                best_recall = float(rec)
                best_threshold = float(thresh)
                best_stats = {
                    "threshold": float(thresh),
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                    "fpr": float(fpr),
                }

    return best_threshold, best_stats


def plot_pr_curve(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    optimal_thresh: float,
    model_name: str,
    save_path: Path,
) -> None:
    """Plot Validation Precision-Recall curve highlighting default 0.50 vs tuned threshold."""
    precisions, recalls, _ = precision_recall_curve(y_val, y_val_prob)
    pr_auc = average_precision_score(y_val, y_val_prob)

    # Operating point at default 0.50 threshold
    pred_default = (y_val_prob >= 0.50).astype(int)
    rec_default = recall_score(y_val, pred_default, zero_division=0)
    prec_default = precision_score(y_val, pred_default, zero_division=0)

    # Operating point at tuned optimal threshold
    pred_opt = (y_val_prob >= optimal_thresh).astype(int)
    rec_opt = recall_score(y_val, pred_opt, zero_division=0)
    prec_opt = precision_score(y_val, pred_opt, zero_division=0)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(recalls, precisions, linewidth=2.2, color="#1f77b4", label=f"{model_name} (PR-AUC = {pr_auc:.4f})")
    ax.scatter(
        [rec_default],
        [prec_default],
        color="#ff7f0e",
        s=90,
        zorder=5,
        label=f"Default 0.50 (P={prec_default:.2f}, R={rec_default:.2f})",
    )
    ax.scatter(
        [rec_opt],
        [prec_opt],
        color="#d62728",
        marker="*",
        s=180,
        zorder=6,
        label=f"Tuned {optimal_thresh:.3f} (P={prec_opt:.2f}, R={rec_opt:.2f})",
    )
    ax.set_title(f"Validation Precision-Recall Curve — {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall (Fraction of Real Failures Caught)")
    ax.set_ylabel("Precision (Fraction of Alerts That Are Real Failures)")
    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_test_confusion_matrix(
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    optimal_thresh: float,
    model_name: str,
    save_path: Path,
) -> None:
    """Save Confusion Matrix figure for the single locked Test evaluation."""
    cm = confusion_matrix(y_test, y_test_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Failure (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Locked Test Confusion Matrix ({model_name} @ t={optimal_thresh:.3f})", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Tune threshold on Validation, save PR curve, and run ONE final locked Test evaluation."""
    project_root = Path(__file__).resolve().parent.parent  # Resolve repo root
    data_path = project_root / "data" / "raw" / "ai4i2020.csv"  # Raw dataset path
    models_dir = project_root / "models"  # Serialized models folder
    figures_dir = project_root / "reports" / "figures"  # Output figures folder
    figures_dir.mkdir(parents=True, exist_ok=True)

    stage4_artifact = joblib.load(models_dir / "best_pipeline_stage4.joblib")  # Load Stage 4 winner
    model_name: str = stage4_artifact["model_name"]
    best_pipeline = stage4_artifact["pipeline"]

    X, y = load_clean_data(data_path)  # Load clean dataset
    _, X_val, X_test, _, y_val, y_test = split_data(X, y)  # Reconstruct exact Val and Test splits

    # Step 1: Tune decision threshold strictly on Validation probabilities
    y_val_prob = best_pipeline.predict_proba(X_val)[:, 1]
    optimal_thresh, val_stats = select_optimal_threshold(y_val.to_numpy(), y_val_prob)

    pr_curve_path = figures_dir / "pr_curve.png"
    plot_pr_curve(y_val.to_numpy(), y_val_prob, optimal_thresh, model_name, pr_curve_path)

    print("=== VALIDATION THRESHOLD TUNING (MAX RECALL @ FALSE ALARM RATE <= 2.0%) ===")
    print(f"Selected Model    : {model_name}")
    print(f"Optimal Threshold : {optimal_thresh:.4f} (vs default 0.5000)")
    print(f"Val Precision     : {val_stats['precision']:.4f}")
    print(f"Val Recall        : {val_stats['recall']:.4f}")
    print(f"Val F1            : {val_stats['f1']:.4f}")
    print(f"Val False Alarm % : {val_stats['fpr'] * 100.0:.2f}%")
    print(f"Saved PR Curve    : {pr_curve_path}")

    # Step 2: Single locked evaluation on the held-out Test set (touched ONCE!)
    y_test_prob = best_pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_prob >= optimal_thresh).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
    test_metrics = {
        "precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_test_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, y_test_prob)),
        "false_alarm_rate": float(fp / (fp + tn)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    cm_path = figures_dir / "test_confusion_matrix.png"
    plot_test_confusion_matrix(y_test.to_numpy(), y_test_pred, optimal_thresh, model_name, cm_path)

    print("\n=== FINAL LOCKED TEST SET EVALUATION (TOUCHED ONCE) ===")
    print(f"Test PR-AUC       : {test_metrics['pr_auc']:.4f}")
    print(f"Test Precision    : {test_metrics['precision']:.4f}")
    print(f"Test Recall       : {test_metrics['recall']:.4f}")
    print(f"Test F1           : {test_metrics['f1']:.4f}")
    print(f"Test False Alarm %: {test_metrics['false_alarm_rate'] * 100.0:.2f}%")
    print(f"Confusion Matrix  : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Saved Conf Matrix : {cm_path}")

    # Step 3: Save final production artifact (full Pipeline + tuned threshold) for Stage 6 CLI
    prod_path = models_dir / "production_model.joblib"
    joblib.dump(
        {
            "model_name": model_name,
            "pipeline": best_pipeline,
            "threshold": optimal_thresh,
            "test_metrics": test_metrics,
        },
        prod_path,
    )
    print(f"\nSaved production bundle to: {prod_path}")


if __name__ == "__main__":
    main()