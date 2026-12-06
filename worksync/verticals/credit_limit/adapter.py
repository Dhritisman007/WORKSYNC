"""Maps a row of the aggregated credit-limit table to the shared
CaseRecord.

Like the collections adapter, the row arriving here is already one row per
customer, produced by `model/build_credit_limit_features.py` from 3.8M
credit-card balance rows. Application-level columns are renamed to the
shared vocabulary (`income_total`, ...) so a reviewer sees the same words
across verticals.
"""

from __future__ import annotations

from typing import Any, Mapping

from worksync.core.schemas.models import CaseRecord, Vertical

# Features read straight through under the aggregation's own column names.
PASSTHROUGH_NUMERIC = [
    "mean_utilisation",
    "max_utilisation",
    "utilisation_latest",
    "utilisation_trend",
    "current_credit_limit",
    "mean_balance",
    "max_balance",
    "paid_minimum_rate",
    "mean_payment",
    "total_drawings",
    "mean_atm_share",
    "drawings_count",
    "dormant_rate",
    "months_observed",
    "n_cards",
    "max_dpd_obs",
    "mean_dpd_obs",
    "limit_income_ratio",
]

NUMERIC_FEATURES = PASSTHROUGH_NUMERIC + [
    "income_total",
    "annuity_amount",
    "age_years",
    "employment_years",
]
CATEGORICAL_FEATURES = ["gender", "income_type", "education_type"]
BOOLEAN_FEATURES = ["currently_in_arrears", "limit_changed_recently", "card_dormant"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES

RAW_COLUMNS = [
    "SK_ID_CURR",
    "mean_utilisation",
    "max_utilisation",
    "utilisation_latest",
    "utilisation_earliest",
    "utilisation_trend",
    "current_credit_limit",
    "min_credit_limit",
    "mean_balance",
    "max_balance",
    "paid_minimum_rate",
    "mean_payment",
    "total_drawings",
    "mean_atm_share",
    "drawings_count",
    "dormant_months",
    "dormant_rate",
    "months_observed",
    "n_cards",
    "max_dpd_obs",
    "mean_dpd_obs",
    "limit_changed",
    "limit_income_ratio",
    "CODE_GENDER",
    "AMT_INCOME_TOTAL",
    "AMT_ANNUITY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "age_years",
    "employment_years",
]

TARGET_COLUMN = "limit_increase_risk"

DORMANT_RATE_THRESHOLD = 0.8  # card unused in 80%+ of observed months


def _num(row: Mapping[str, Any], col: str) -> float | None:
    value = row.get(col)
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f


def engineer_features(row: Mapping[str, Any]) -> dict[str, Any]:
    features: dict[str, Any] = {name: _num(row, name) for name in PASSTHROUGH_NUMERIC}
    features.update(
        {
            "income_total": _num(row, "AMT_INCOME_TOTAL"),
            "annuity_amount": _num(row, "AMT_ANNUITY"),
            "age_years": _num(row, "age_years"),
            "employment_years": _num(row, "employment_years"),
            "gender": row.get("CODE_GENDER"),
            "income_type": row.get("NAME_INCOME_TYPE"),
            "education_type": row.get("NAME_EDUCATION_TYPE"),
        }
    )
    # bool() casts: these come from pandas as numpy.bool_, which pydantic
    # refuses to serialise (guarded in tests/test_credit_limit_vertical.py).
    max_dpd = _num(row, "max_dpd_obs")
    limit_changed = _num(row, "limit_changed")
    dormant = _num(row, "dormant_rate")
    features["currently_in_arrears"] = bool(max_dpd is not None and max_dpd > 0)
    features["limit_changed_recently"] = bool(limit_changed is not None and limit_changed > 0)
    features["card_dormant"] = bool(
        dormant is not None and dormant >= DORMANT_RATE_THRESHOLD
    )
    return features


def row_to_case(row: Mapping[str, Any], index: int) -> CaseRecord:
    customer_id = row.get("SK_ID_CURR")
    entity_id = str(customer_id) if customer_id is not None else f"cardholder-{index}"
    return CaseRecord(
        case_id=f"credit_limit-{entity_id}",
        vertical=Vertical.CREDIT_LIMIT,
        entity_id=entity_id,
        features=engineer_features(row),
    )
