"""End-to-end training, cross-validation, hyperparameter tuning, and artifact export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from song_virality.data import load_dataset, make_train_test_split
from song_virality.evaluate import (
    bootstrap_ci,
    compute_classification_metrics,
    compute_genre_slices,
    save_confusion_and_importance_plot,
    save_genre_slice_plot,
    save_pca_and_ablation_plot,
    save_roc_pr_curves,
    save_target_and_genre_plot,
)
from song_virality.features import build_preprocessor

CV_SCORING = {
    "accuracy": "accuracy",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Construct baseline and classical ML pipelines for pre-release comparison."""
    return {
        "Dummy (Majority)": Pipeline(
            [
                ("prep", build_preprocessor(include_streams=False, engineer_features=True)),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "LogisticRegression + PCA(95%)": Pipeline(
            [
                ("prep", build_preprocessor(include_streams=False, engineer_features=True)),
                ("pca", PCA(n_components=0.95, random_state=42)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "LogisticRegression (Engineered)": Pipeline(
            [
                ("prep", build_preprocessor(include_streams=False, engineer_features=True)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "RandomForest + PCA(95%)": Pipeline(
            [
                ("prep", build_preprocessor(include_streams=False, engineer_features=True)),
                ("pca", PCA(n_components=0.95, random_state=42)),
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "RandomForest (Engineered)": Pipeline(
            [
                ("prep", build_preprocessor(include_streams=False, engineer_features=True)),
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "HistGradientBoosting (Default)": Pipeline(
            [
                ("prep", build_preprocessor(include_streams=False, engineer_features=True)),
                ("clf", HistGradientBoostingClassifier(random_state=42)),
            ]
        ),
    }


def tune_hist_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> tuple[Pipeline, dict[str, Any]]:
    """Run RandomizedSearchCV on HistGradientBoostingClassifier optimizing ROC-AUC."""
    base_pipe = Pipeline(
        [
            ("prep", build_preprocessor(include_streams=False, engineer_features=True)),
            ("clf", HistGradientBoostingClassifier(random_state=42)),
        ]
    )
    param_dist = {
        "clf__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "clf__max_iter": [150, 250, 350],
        "clf__max_leaf_nodes": [15, 31, 63],
        "clf__min_samples_leaf": [15, 25, 40],
        "clf__l2_regularization": [0.0, 0.1, 1.0, 5.0],
    }
    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_dist,
        n_iter=16,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, {k.replace("clf__", ""): v for k, v in search.best_params_.items()}


def run_leakage_ablation(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare pre-release vs leaky post-release ('streams') model performance."""
    rows: list[dict[str, Any]] = []
    specs = [
        ("LogisticRegression + PCA", True),
        ("HistGradientBoosting", False),
    ]
    for regime, include_streams in (("pre_release", False), ("with_streams_leakage", True)):
        X_tr, X_te, y_tr, y_te = make_train_test_split(df, include_streams=include_streams)
        for label, use_pca in specs:
            steps: list[tuple[str, Any]] = [
                ("prep", build_preprocessor(include_streams=include_streams, engineer_features=True))
            ]
            if use_pca:
                steps.append(("pca", PCA(n_components=0.95, random_state=42)))
                steps.append(("clf", LogisticRegression(max_iter=1000, random_state=42)))
            else:
                steps.append(("clf", HistGradientBoostingClassifier(random_state=42)))
            pipe = Pipeline(steps)
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_te)
            y_prob = pipe.predict_proba(X_te)[:, 1]
            metrics = compute_classification_metrics(y_te, y_pred, y_prob)
            rows.append({"regime": regime, "model": label, **metrics})
    return rows


def train_and_evaluate(
    csv_path: str | Path | None = None,
    output_dir: str | Path = ".",
) -> dict[str, Any]:
    """Run complete training, CV, ablation, slice analysis, and save artifacts."""
    root = Path(output_dir)
    artifacts_dir = root / "artifacts"
    reports_dir = root / "reports"
    figures_dir = reports_dir / "figures"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(csv_path)
    save_target_and_genre_plot(df, figures_dir / "01_target_and_genre_virality.png")

    X_train, X_test, y_train, y_test = make_train_test_split(df, include_streams=False)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pipelines = build_candidate_pipelines()
    tuned_hgb, best_hgb_params = tune_hist_gradient_boosting(X_train, y_train, cv)
    pipelines["HistGradientBoosting (Tuned)"] = tuned_hgb

    results: list[dict[str, Any]] = []
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in pipelines.items():
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_classification_metrics(y_test, y_pred, y_prob)
        cis = bootstrap_ci(y_test.values, y_prob, y_pred) if name != "Dummy (Majority)" else {}

        if name != "Dummy (Majority)":
            curve_data[name] = (y_prob, y_pred)

        results.append(
            {
                "model": name,
                "cv_roc_auc_mean": float(cv_res["test_roc_auc"].mean()),
                "cv_roc_auc_std": float(cv_res["test_roc_auc"].std()),
                "cv_f1_mean": float(cv_res["test_f1"].mean()),
                "cv_accuracy_mean": float(cv_res["test_accuracy"].mean()),
                **{f"test_{k}": v for k, v in test_metrics.items()},
                **cis,
            }
        )

    best_row = max((r for r in results if r["model"] != "Dummy (Majority)"), key=lambda r: r["test_roc_auc"])
    best_name = best_row["model"]
    best_pipe = fitted_models[best_name]
    best_prob, best_pred = curve_data[best_name]

    # PCA explained variance diagnostic
    prep_only = build_preprocessor(include_streams=False, engineer_features=True)
    X_train_scaled = prep_only.fit_transform(X_train)
    pca_full = PCA(random_state=42).fit(X_train_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    ablation_rows = run_leakage_ablation(df)
    save_pca_and_ablation_plot(cum_var, ablation_rows, figures_dir / "02_pca_scree_and_leakage.png")
    save_roc_pr_curves(curve_data, y_test.values, figures_dir / "03_model_roc_pr_curves.png")

    # Permutation importance on raw input columns of X_test
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    save_confusion_and_importance_plot(
        y_test.values,
        best_pred,
        imp_df,
        best_name,
        figures_dir / "04_confusion_and_feature_importance.png",
    )

    slice_rows = compute_genre_slices(X_test, y_test, best_pred, best_prob)
    save_genre_slice_plot(slice_rows, best_name, figures_dir / "05_genre_slice_performance.png")

    # Save model artifact and structured metrics
    joblib.dump(best_pipe, artifacts_dir / "best_model.joblib")
    summary = {
        "dataset": {
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "viral_positive_rate": float(df["viral"].mean()),
            "pre_release_raw_features": list(X_train.columns),
            "engineered_feature_dim": int(X_train_scaled.shape[1]),
            "pca_95_components": int(np.argmax(cum_var >= 0.95) + 1),
        },
        "best_model": best_name,
        "best_hgb_tuned_params": best_hgb_params,
        "model_comparison": results,
        "leakage_ablation": ablation_rows,
        "top_permutation_importances": imp_df.to_dict(orient="records"),
        "genre_slices": slice_rows,
    }
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    (artifacts_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "best_model": best_name,
                "input_features": list(X_train.columns),
                "test_roc_auc": best_row["test_roc_auc"],
                "test_f1": best_row["test_f1"],
                "test_accuracy": best_row["test_accuracy"],
            },
            indent=2,
        )
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate song virality ML pipeline.")
    parser.add_argument("--csv", type=str, default=None, help="Optional path to viral_songs.csv")
    parser.add_argument("--output-dir", type=str, default=".", help="Project root for artifacts and reports")
    args = parser.parse_args()

    summary = train_and_evaluate(csv_path=args.csv, output_dir=args.output_dir)
    print(f"Best model: {summary['best_model']}")
    for row in summary["model_comparison"]:
        print(
            f"  {row['model']:34s} | CV AUC={row['cv_roc_auc_mean']:.4f} | "
            f"Test AUC={row['test_roc_auc']:.4f} | Test F1={row['test_f1']:.4f} | Acc={row['test_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
