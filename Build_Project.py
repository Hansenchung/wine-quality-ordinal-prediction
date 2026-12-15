import ast
import json
from pathlib import Path

DOWNLOADS_DIR = Path.home() / "Downloads"
WINE_DATA_DIR = DOWNLOADS_DIR / "wine-quality-data"

pipeline_code = '''"""Wine Quality Prediction Pipeline.

Includes:
- Local CSV loading from a data folder with automatic fallback to the UCI URL
- Optional deduplication and domain feature engineering (SO2 ratio, bound SO2, total acidity, alcohol/density)
- Cumulative-link ordinal classifier (Frank & Hall ordinal decomposition)
- Multinomial Logistic Regression and Random Forest baselines
- Evaluation with Quadratic Weighted Kappa (QWK), MAE, and macro-F1
- Feature importance (permutation + SHAP with automatic fallback)
- Production QC batch-threshold tuning (flagging low-quality batches <= threshold)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality"
RED_FILE = "winequality-red.csv"
WHITE_FILE = "winequality-white.csv"
DOWNLOADS_DIR = Path.home() / "Downloads"
WINE_DATA_DIR = DOWNLOADS_DIR / "wine-quality-data"


def _read_wine_csv(filename: str, data_dir: Path | str | None) -> pd.DataFrame:
    """Read a wine CSV from data_dir if present, otherwise fall back to the UCI URL."""
    if data_dir is not None:
        local_path = Path(data_dir) / filename
        if local_path.is_file():
            return pd.read_csv(local_path, sep=";")

        nested_path = Path(data_dir) / "data" / filename
        if nested_path.is_file():
            return pd.read_csv(nested_path, sep=";")
    return pd.read_csv(f"{UCI_BASE}/{filename}", sep=";")


def load_wine_data(
    data_dir: Path | str | None = WINE_DATA_DIR,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Load red and white wine CSVs from data_dir (with UCI URL fallback) and engineer QC features."""
    red = _read_wine_csv(RED_FILE, data_dir).assign(is_red=1)
    white = _read_wine_csv(WHITE_FILE, data_dir).assign(is_red=0)
    df = pd.concat([red, white], ignore_index=True)

    if deduplicate:
        df = df.drop_duplicates().reset_index(drop=True)

    df["so2_ratio"] = df["free sulfur dioxide"] / (df["total sulfur dioxide"] + 1e-6)
    df["bound_so2"] = df["total sulfur dioxide"] - df["free sulfur dioxide"]
    df["total_acidity"] = df["fixed acidity"] + df["volatile acidity"]
    df["alcohol_to_density"] = df["alcohol"] / df["density"]
    return df


class OrdinalThresholdClassifier(BaseEstimator, ClassifierMixin):
    """Frank & Hall ordinal classifier using K-1 binary estimators P(y > c_k)."""

    def __init__(self, base_estimator: BaseEstimator | None = None) -> None:
        self.base_estimator = base_estimator

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "OrdinalThresholdClassifier":
        y_arr = np.asarray(y)
        self.classes_ = np.sort(np.unique(y_arr))
        template = self.base_estimator or Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ])
        self.estimators_ = []
        for threshold in self.classes_[:-1]:
            est = clone(template)
            est.fit(X, (y_arr > threshold).astype(int))
            self.estimators_.append(est)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        exceed_probs = np.column_stack([est.predict_proba(X)[:, 1] for est in self.estimators_])
        # Enforce monotonicity P(y > c_1) >= P(y > c_2) >= ...
        exceed_probs = np.minimum.accumulate(exceed_probs, axis=1)

        n_samples = exceed_probs.shape[0]
        n_classes = len(self.classes_)
        probs = np.zeros((n_samples, n_classes), dtype=float)
        probs[:, 0] = 1.0 - exceed_probs[:, 0]
        for k in range(1, n_classes - 1):
            probs[:, k] = exceed_probs[:, k - 1] - exceed_probs[:, k]
        probs[:, -1] = exceed_probs[:, -1]

        probs = np.clip(probs, 0.0, 1.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        return np.where(row_sums > 0, probs / row_sums, 1.0 / n_classes)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, BaseEstimator]:
    """Fit and compare multinomial Logistic Regression, Ordinal Logistic Regression, and Random Forest."""
    models: dict[str, BaseEstimator] = {
        "Multinomial Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ]),
        "Ordinal Threshold Logistic": OrdinalThresholdClassifier(
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
            ])
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in models.items():
        cv_scores = cross_validate(
            model, X_train, y_train, cv=cv, scoring=["f1_macro", "neg_mean_absolute_error"]
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        qwk = cohen_kappa_score(y_test, preds, weights="quadratic")
        print(f"\\n=== {name} ===")
        print(
            f"CV macro-F1: {cv_scores['test_f1_macro'].mean():.3f} | "
            f"Test macro-F1: {f1_score(y_test, preds, average='macro'):.3f} | "
            f"Test MAE: {mean_absolute_error(y_test, preds):.3f} | "
            f"Test QWK: {qwk:.3f}"
        )
        print(classification_report(y_test, preds, zero_division=0))
    return models


def plot_feature_importance(
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Save SHAP beeswarm plot (if shap is installed) and permutation importance chart."""
    output_dir.mkdir(parents=True, exist_ok=True)

    perm = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=42, scoring="neg_mean_absolute_error", n_jobs=-1
    )
    order = np.argsort(perm.importances_mean)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(X_test.columns[order], perm.importances_mean[order], color="#5B2333")
    ax.set_xlabel("Mean decrease in negative MAE (higher = more important)")
    ax.set_title("Permutation Feature Importance (Test Set)")
    fig.tight_layout()
    fig.savefig(output_dir / "permutation_importance.png", dpi=150)
    plt.close(fig)

    try:
        import shap

        sample = X_test.sample(n=min(300, len(X_test)), random_state=42)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)
        shap.summary_plot(shap_values, sample, show=False)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_summary.png", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"Skipping SHAP plot ({exc}). Install with: pip install shap")


def tune_reject_threshold(
    model: OrdinalThresholdClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    max_reject_quality: int = 5,
    min_recall: float = 0.85,
    output_dir: Path = DOWNLOADS_DIR / "wine-quality-artifacts",
) -> float:
    """Tune probability cutoff for flagging batches with quality <= max_reject_quality."""
    output_dir.mkdir(parents=True, exist_ok=True)
    probs = model.predict_proba(X_test)
    reject_mask = model.classes_ <= max_reject_quality
    p_reject = probs[:, reject_mask].sum(axis=1)
    y_reject = (y_test <= max_reject_quality).astype(int)

    precision, recall, thresholds = precision_recall_curve(y_reject, p_reject)
    valid = np.where(recall[:-1] >= min_recall)[0]
    best_idx = (
        valid[np.argmax(precision[valid])]
        if len(valid)
        else int(np.argmax(2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-9)))
    )
    best_threshold = float(thresholds[best_idx])

    flagged = (p_reject >= best_threshold).astype(int)
    print(
        f"\\n=== Batch QC Threshold (quality <= {max_reject_quality}) ===\\n"
        f"Target min recall: {min_recall:.2f} -> Cutoff P(reject) >= {best_threshold:.3f}\\n"
        f"Achieved precision: {precision[best_idx]:.3f} | recall: {recall[best_idx]:.3f} | "
        f"flagged batches: {flagged.mean():.1%}"
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(recall, precision, color="#5B2333", lw=2, label="PR curve")
    ax.scatter(
        recall[best_idx],
        precision[best_idx],
        color="#C88A2E",
        s=70,
        zorder=5,
        label=f"Cutoff = {best_threshold:.2f}",
    )
    ax.set_xlabel("Recall (defective/blend batches caught)")
    ax.set_ylabel("Precision (flagged batches truly <= threshold)")
    ax.set_title(f"QC Rejection Curve (quality <= {max_reject_quality})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "qc_threshold_pr_curve.png", dpi=150)
    plt.close(fig)
    return best_threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="Run wine quality ordinal & QC threshold pipeline.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=WINE_DATA_DIR,
        help="Folder containing the extracted winequality-red.csv and winequality-white.csv.",
    )
    parser.add_argument("--keep-duplicates", action="store_true", help="Keep exact duplicate lab rows.")
    parser.add_argument("--max-reject-quality", type=int, default=5, help="Upper bound of reject/blend tier.")
    parser.add_argument("--min-recall", type=float, default=0.85, help="Minimum recall for reject/blend batches.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DOWNLOADS_DIR / "wine-quality-artifacts",
        help="Directory for saved plots.",
    )
    args = parser.parse_args()

    df = load_wine_data(data_dir=args.data_dir, deduplicate=not args.keep_duplicates)
    X = df.drop(columns=["quality"])
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = evaluate_models(X_train, X_test, y_train, y_test)
    plot_feature_importance(models["Random Forest"], X_test, y_test, args.output_dir)
    tune_reject_threshold(
        models["Ordinal Threshold Logistic"],
        X_test,
        y_test,
        max_reject_quality=args.max_reject_quality,
        min_recall=args.min_recall,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
'''

ast.parse(pipeline_code)
pipeline_path = DOWNLOADS_DIR / "wine_quality_pipeline.py"
notebook_path = DOWNLOADS_DIR / "wine_quality_prediction.ipynb"

pipeline_path.write_text(pipeline_code, encoding="utf-8")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


notebook = {
    "cells": [
        md_cell(
            "# Wine Quality Prediction & Production QC\n\n"
            "End-to-end workflow using the UCI *Vinho Verde* red and white datasets:\n"
            "1. Local CSV loading from `data/` with automatic fallback to the UCI URL, deduplication, and domain feature engineering\n"
            "2. Ordinal threshold regression (Frank & Hall decomposition) vs. multinomial Logistic Regression & Random Forest\n"
            "3. Permutation & SHAP feature-importance analysis\n"
            "4. Batch-threshold tuning for pre-bottling reject/blend decisions"
        ),
        code_cell(
            "from pathlib import Path\n"
            "from sklearn.model_selection import train_test_split\n"
            "from wine_quality_pipeline import (\n"
            "    evaluate_models,\n"
            "    load_wine_data,\n"
            "    plot_feature_importance,\n"
            "    tune_reject_threshold,\n"
            ")\n\n"
            "data_dir = Path.home() / 'Downloads' / 'wine-quality-data'\n"
            "df = load_wine_data(data_dir=data_dir, deduplicate=True)\n"
            "print(f'Using Downloads folder: {data_dir}')\n"
            "print(f'Loaded {len(df):,} unique wine samples; quality counts:')\n"
            "print(df['quality'].value_counts().sort_index())"
        ),
        md_cell("## 1. Train & Compare Ordinal vs. Nominal Classifiers"),
        code_cell(
            "X = df.drop(columns=['quality'])\n"
            "y = df['quality']\n\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    X, y, test_size=0.2, random_state=42, stratify=y\n"
            ")\n"
            "models = evaluate_models(X_train, X_test, y_train, y_test)"
        ),
        md_cell("## 2. Permutation & SHAP Feature Importance"),
        code_cell(
            "out_dir = Path.home() / 'Downloads' / 'wine-quality-artifacts'\n"
            "plot_feature_importance(models['Random Forest'], X_test, y_test, out_dir)\n"
            "print('Saved plots to:', sorted(p.name for p in out_dir.glob('*.png')))"
        ),
        md_cell("## 3. Production QC Batch-Threshold Tuning"),
        code_cell(
            "cutoff = tune_reject_threshold(\n"
            "    models['Ordinal Threshold Logistic'],\n"
            "    X_test,\n"
            "    y_test,\n"
            "    max_reject_quality=5,\n"
            "    min_recall=0.85,\n"
            "    output_dir=out_dir,\n"
            ")"
        ),
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

notebook_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Saved {pipeline_path}")
print(f"Saved {notebook_path}")