"""Trains the credit_limit / early-warning vertical's model on the
aggregated table written by `build_credit_limit_features.py`.

Same shape as the other verticals' trainers: LightGBM (primary,
isotonic-calibrated) + XGBoost (comparison baseline only).

One difference worth naming: the input here is already one row per
customer, aggregated from 23.6M behavioural rows over a fixed observation
window. The temporal split that prevents leakage happens in the build step,
not here, so this file is a near-copy of the insurance trainer.

Run with:
    python -m worksync.verticals.credit_limit.model.build_credit_limit_features
    python -m worksync.verticals.credit_limit.model.train
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from worksync.core.integrity import write_manifest
from worksync.verticals.credit_limit.adapter import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    engineer_features,
)

SEED = 42
DATA_PATH = Path("worksync/data/processed/credit_limit_features.csv")
ARTIFACT_DIR = Path("worksync/verticals/credit_limit/model/artifacts")
REPORT_PATH = Path("worksync/docs/credit_limit_model_report.md")
MODEL_VERSION = "credit-limit-lgbm-0.1.0"
REPORT_THRESHOLD = 0.5


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.apply(lambda row: engineer_features(row), axis=1, result_type="expand")
    for col in BOOLEAN_FEATURES:
        engineered[col] = engineered[col].astype(float)
    return engineered[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES]


def make_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipe, NUMERIC_FEATURES + BOOLEAN_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


# Like collections, this vertical's base rate (1.97%) makes the 0.35/0.65
# grey band the first four verticals share useless: a correctly calibrated
# model puts nearly all its mass well below 0.35, so the inherited band
# would auto-decide almost everything. AUTO_APPROVE_BELOW is set from this
# vertical's own test-split score distribution — see the model report for
# what the threshold auto-approves and what it misses.
#
# Note that the threshold has a narrower job here than in collections.
# CL-CONSENT-001 is an always-true hard rule (RBI forbids a unilateral
# limit increase), so every case escalates on the hard-flag branch before
# the band is consulted. The score and band are still computed and logged —
# they rank the reviewer's queue — but they cannot decide a case alone.
AUTO_APPROVE_BELOW = 0.0254


def confidence_band(
    probability: float, low: float = AUTO_APPROVE_BELOW, high: float = 1.0
) -> str:
    """Confidence for a one-sided decision.

    There is no automated adverse action here — the worst outcome is "a
    human looks at it" — so this is deliberately two-sided only on the safe
    end. A fixed +/-0.15 margin, as the other verticals use, spans this
    vertical's entire score range and would label everything "high".
    """
    if probability < low:
        return "high"
    if probability < high:
        return "low"
    return "high"


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"loading {DATA_PATH} ...")
    if not DATA_PATH.exists():
        raise SystemExit(
            f"{DATA_PATH} not found — run:\n"
            "  python -m worksync.verticals.credit_limit.model."
            "build_credit_limit_features"
        )
    df = pd.read_csv(DATA_PATH)
    y = df[TARGET_COLUMN].astype(int).to_numpy()
    print(f"{len(df)} customers, positive rate={y.mean():.4f}")

    print("engineering features ...")
    X = build_feature_matrix(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED
    )

    scale_pos_weight = (y_fit == 0).sum() / max((y_fit == 1).sum(), 1)
    print(f"scale_pos_weight={scale_pos_weight:.3f}")

    preprocessor = make_preprocessor()
    Xt_fit = preprocessor.fit_transform(X_fit)
    Xt_cal = preprocessor.transform(X_cal)
    Xt_test = preprocessor.transform(X_test)

    print("training LightGBM (primary) ...")
    lgbm = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        scale_pos_weight=scale_pos_weight,
        random_state=SEED,
        verbose=-1,
    )
    lgbm.fit(Xt_fit, y_fit)

    print("calibrating LightGBM (prefit isotonic on held-out split) ...")
    calibrated_lgbm = CalibratedClassifierCV(FrozenEstimator(lgbm), method="isotonic")
    calibrated_lgbm.fit(Xt_cal, y_cal)

    lgbm_raw_proba = lgbm.predict_proba(Xt_test)[:, 1]
    lgbm_cal_proba = calibrated_lgbm.predict_proba(Xt_test)[:, 1]

    print("training XGBoost (comparison baseline only) ...")
    xgboost_model = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=SEED,
    )
    xgboost_model.fit(Xt_fit, y_fit)
    xgb_proba = xgboost_model.predict_proba(Xt_test)[:, 1]

    def summarize(name: str, proba: np.ndarray) -> dict:
        preds = (proba >= REPORT_THRESHOLD).astype(int)
        cm = confusion_matrix(y_test, preds).tolist()
        return {
            "model": name,
            "auc": round(float(roc_auc_score(y_test, proba)), 4),
            "ks": round(ks_statistic(y_test, proba), 4),
            "brier": round(float(brier_score_loss(y_test, proba)), 4),
            "confusion_matrix_at_0.5": cm,
        }

    results = [
        summarize("lightgbm_raw", lgbm_raw_proba),
        summarize("lightgbm_calibrated (primary)", lgbm_cal_proba),
        summarize("xgboost_baseline", xgb_proba),
    ]
    for r in results:
        print(r)

    print("saving artifacts ...")
    joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")
    joblib.dump(lgbm, ARTIFACT_DIR / "lgbm_base.joblib")
    joblib.dump(calibrated_lgbm, ARTIFACT_DIR / "lgbm_calibrated.joblib")
    joblib.dump(xgboost_model, ARTIFACT_DIR / "xgboost_baseline.joblib")

    (ARTIFACT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": MODEL_VERSION,
                "seed": SEED,
                "n_train_rows": int(len(X_train)),
                "n_test_rows": int(len(X_test)),
                "positive_rate": round(float(y.mean()), 4),
                "results": results,
            },
            indent=2,
        )
    )

    # Seal the artifacts, and do it *last* — after every file in the directory
    # exists, metadata.json included. Sealing before that wrote a manifest
    # covering the previous run's metadata, which went unnoticed because
    # training is deterministic: the stale digest matched until a retrain
    # genuinely changed the metrics. A tripwire that only passes while nothing
    # changes is not a tripwire. The manifest sits outside the (gitignored)
    # artifact directory and *is* tracked, so a retrain shows up as a
    # reviewable diff, and inference refuses to unpickle a digest mismatch.
    manifest = write_manifest(ARTIFACT_DIR)
    print(f"sealed artifacts -> {manifest} (commit this file)")

    write_report(results, len(df), float(y.mean()), len(X_train), len(X_test))
    print(f"wrote {REPORT_PATH}")


def write_report(results, n_rows, positive_rate, n_train, n_test) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Credit limit / early-warning vertical — model report",
        "",
        "Generated by `worksync/verticals/credit_limit/model/train.py`.",
        "Numbers below are from an actual run, not estimated.",
        "",
        f"- Dataset: {n_rows} cardholders aggregated from Home Credit",
        "  `credit_card_balance.csv` (3.8M rows) by",
        "  `build_credit_limit_features.py`.",
        f"- Label: entered RBI SMA-0 (1+ days overdue) during the forward",
        f"  window, rate {positive_rate:.4f}.",
        "- **Strict temporal split**: features come only from months -12..-7,",
        "  the label only from months -6..-1. No feature can see the period it",
        "  predicts.",
        "- **Cohort excludes cardholders already 30+ days past due** in the",
        "  observation window — those are a collections question, not a",
        "  limit-increase question.",
        "- **Label caveat**: delinquency is observed at the cardholder's",
        "  *existing* limit. The counterfactual — what would happen if the",
        "  limit were raised — is not in this data and cannot be recovered",
        "  from it. The model answers the narrower question 'is this account",
        "  heading for trouble as it stands', a necessary but not sufficient",
        "  condition for an increase.",
        f"- Split: stratified {n_train} train / {n_test} test (80/20), seed 42.",
        "- Primary model: LightGBM, isotonic-calibrated (prefit on a held-out",
        "  slice of the training split). XGBoost is a comparison baseline only.",
        "",
        "## Metrics (test split)",
        "",
        "| Model | AUC | KS | Brier |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['model']} | {r['auc']} | {r['ks']} | {r['brier']} |")

    lines += ["", "## Confusion matrix at 0.5 threshold", ""]
    for r in results:
        cm = r["confusion_matrix_at_0.5"]
        lines += [
            f"**{r['model']}**",
            "",
            "|  | pred: safe | pred: at risk |",
            "|---|---|---|",
            f"| actual: stayed current | {cm[0][0]} | {cm[0][1]} |",
            f"| actual: entered SMA | {cm[1][0]} | {cm[1][1]} |",
            "",
        ]

    lines += [
        "## Notes",
        "",
        "- 0.5 is a reporting threshold for this table only; the Manager",
        "  Agent's real bands come from",
        "  `verticals/credit_limit/manager_config.yaml`.",
        "- `SK_ID_CURR` is an identifier, not a feature.",
        "- The label is a regulatory category (SMA-0), not a proxy invented",
        "  for this project — see `rules.yaml` for the citation.",
        "- No case can be auto-approved: RBI Credit Card Directions, 2022",
        "  para 11(b) forbids a unilateral limit increase, so CL-CONSENT-001",
        "  escalates every case. The score ranks the reviewer's queue.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
