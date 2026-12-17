"""Evaluation metrics, slice analysis, and Matplotlib/Seaborn figure generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sns.set_theme(style="whitegrid", context="notebook")


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute core binary classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute 95% bootstrap confidence intervals for ROC-AUC and F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs: list[float] = []
    f1s: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, y_prob[idx])))
        f1s.append(float(f1_score(yt, y_pred[idx], zero_division=0)))

    return {
        "roc_auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
    }


def compute_genre_slices(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate per-genre accuracy, F1, and ROC-AUC on held-out test slices."""
    frame = pd.DataFrame(
        {
            "genre": X_test["genre"].values,
            "y_true": y_test.values,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }
    )
    rows: list[dict[str, Any]] = []
    for genre, grp in frame.groupby("genre"):
        yt = grp["y_true"].values
        yp = grp["y_pred"].values
        ypr = grp["y_prob"].values
        auc = float(roc_auc_score(yt, ypr)) if len(np.unique(yt)) > 1 else None
        rows.append(
            {
                "genre": str(genre),
                "support": int(len(grp)),
                "viral_rate": float(yt.mean()),
                "accuracy": float(accuracy_score(yt, yp)),
                "f1": float(f1_score(yt, yp, zero_division=0)),
                "roc_auc": auc,
            }
        )
    return sorted(rows, key=lambda r: r["viral_rate"], reverse=True)


def save_target_and_genre_plot(df: pd.DataFrame, out_path: Path) -> None:
    """Plot overall target class balance and virality rate across genres."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    counts = df["viral"].value_counts().sort_index()
    colors = ["#4c72b0", "#dd8452"]
    axes[0].bar(["Non-Viral (0)", "Viral (1)"], counts.values, color=colors, width=0.55)
    for i, val in enumerate(counts.values):
        pct = 100.0 * val / len(df)
        axes[0].text(i, val + 120, f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[0].set_title("Target Class Distribution (n=10,000)")
    axes[0].set_ylabel("Track Count")
    axes[0].set_ylim(0, max(counts.values) * 1.18)

    genre_rates = df.groupby("genre")["viral"].mean().sort_values(ascending=True)
    palette = sns.color_palette("viridis", len(genre_rates))
    axes[1].barh(genre_rates.index, genre_rates.values * 100.0, color=palette)
    for i, val in enumerate(genre_rates.values):
        axes[1].text(val * 100.0 + 1.0, i, f"{val * 100:.1f}%", va="center", fontsize=9)
    axes[1].set_title("Virality Rate by Genre")
    axes[1].set_xlabel("Viral Share (%)")
    axes[1].set_xlim(0, 78)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_pca_and_ablation_plot(
    pca_cum_variance: np.ndarray,
    ablation_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot PCA cumulative variance curve and leakage ablation comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    n_comps = np.arange(1, len(pca_cum_variance) + 1)
    axes[0].plot(n_comps, pca_cum_variance * 100.0, marker="o", linewidth=2, color="#2b5c8f")
    axes[0].axhline(95.0, color="#c44e52", linestyle="--", label="95% Variance Threshold")
    n_95 = int(np.argmax(pca_cum_variance >= 0.95) + 1)
    axes[0].axvline(n_95, color="#55a868", linestyle=":", label=f"{n_95} Components")
    axes[0].set_title("PCA Cumulative Explained Variance (Pre-Release Features)")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Explained Variance (%)")
    axes[0].set_ylim(0, 103)
    axes[0].legend(loc="lower right")

    df_ab = pd.DataFrame(ablation_rows)
    x = np.arange(len(df_ab["model"].unique()))
    models = df_ab["model"].unique().tolist()
    pre = [df_ab[(df_ab["model"] == m) & (df_ab["regime"] == "pre_release")]["roc_auc"].iloc[0] for m in models]
    leaky = [df_ab[(df_ab["model"] == m) & (df_ab["regime"] == "with_streams_leakage")]["roc_auc"].iloc[0] for m in models]

    w = 0.35
    b1 = axes[1].bar(x - w / 2, pre, width=w, label="Pre-Release (No Leakage)", color="#4c72b0")
    b2 = axes[1].bar(x + w / 2, leaky, width=w, label="With 'streams' (Target Leakage)", color="#c44e52")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("Leakage Ablation: Impact of Dropping Post-Release 'streams'")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=12, ha="right")
    axes[1].set_ylabel("Test ROC-AUC")
    axes[1].set_ylim(0.5, 1.05)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_roc_pr_curves(
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]],
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    """Plot ROC and Precision-Recall curves across evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = sns.color_palette("tab10", len(curve_data))

    for (name, (y_prob, _)), color in zip(curve_data.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC={auc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap_val = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, lw=2, color=color, label=f"{name} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_title("ROC Curves (Test Set, Pre-Release)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    baseline_prevalence = float(np.mean(y_test))
    axes[1].axhline(baseline_prevalence, color="k", linestyle="--", lw=1, alpha=0.6, label=f"No-Skill ({baseline_prevalence:.2f})")
    axes[1].set_title("Precision-Recall Curves (Test Set, Pre-Release)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_confusion_and_importance_plot(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    importances_df: pd.DataFrame,
    best_model_name: str,
    out_path: Path,
) -> None:
    """Plot confusion matrix and top permutation feature importances for best model."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Viral (0)", "Viral (1)"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].grid(False)
    axes[0].set_title(f"Confusion Matrix — {best_model_name}")

    top_imp = importances_df.head(12).iloc[::-1]
    axes[1].barh(top_imp["feature"], top_imp["importance_mean"], xerr=top_imp["importance_std"], color="#4c72b0")
    axes[1].set_title("Top Permutation Feature Importances (ROC-AUC Drop)")
    axes[1].set_xlabel("Mean Decrease in Test ROC-AUC")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_genre_slice_plot(slice_rows: list[dict[str, Any]], best_model_name: str, out_path: Path) -> None:
    """Plot per-genre slice accuracy and F1 score."""
    df_s = pd.DataFrame(slice_rows).sort_values("f1", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y_pos = np.arange(len(df_s))
    h = 0.36
    ax.barh(y_pos - h / 2, df_s["accuracy"], height=h, label="Accuracy", color="#4c72b0")
    ax.barh(y_pos + h / 2, df_s["f1"], height=h, label="F1-Score (Viral=1)", color="#dd8452")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{g} (n={n}, {r*100:.0f}% viral)" for g, n, r in zip(df_s["genre"], df_s["support"], df_s["viral_rate"])])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Score")
    ax.set_title(f"Genre Slice Error Analysis — {best_model_name}", pad=38)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
