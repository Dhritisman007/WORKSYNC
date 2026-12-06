"""Maps a row of the aggregated collections table to the shared CaseRecord.

The row this adapter receives is **not** raw source data: it is one row per
customer produced by `model/build_collections_features.py`, which collapses
10.0M POS/cash-balance rows and 13.6M instalment rows into per-customer
repayment behaviour over a fixed observation window.

That is the one structural difference between this vertical and verticals
1-4, where a source row was already a case. The difference is handled
entirely in the build step, so by the time anything reaches the core agents
the shape is identical to every other vertical — which is the point of the
experiment in `docs/extensibility_experiment.md`.

Feature names are the aggregation's own column names (snake_case already),
with the four application-level columns renamed to match the loan
vertical's vocabulary (`income_total`, `credit_amount`, ...) so that a
reviewer reading a loan case and a collections case sees the same words for
the same things.
"""

from __future__ import annotations

from typing import Any, Mapping

from worksync.core.schemas.models import CaseRecord, Vertical

# Behavioural features whose feature name is already the aggregation's own
# column name, so they are read straight through. Kept as its own list (not
# a slice of NUMERIC_FEATURES) so that reordering either list cannot
# silently change which columns are read.
PASSTHROUGH_NUMERIC = [
    "max_dpd_obs",
    "mean_dpd_obs",
    "max_dpd_def_obs",
    "months_in_arrears",
    "months_observed",
    "active_account_months",
    "n_accounts",
    "instalments_total",
    "instalments_remaining",
    "dpd_latest_month",
    "dpd_trend",
    "arrears_rate",
    "completion_ratio",
    "mean_days_late",
    "max_days_late",
    "late_payment_rate",
    "short_payment_rate",
    "min_pay_ratio",
    "n_instalments_obs",
]

NUMERIC_FEATURES = [
    "max_dpd_obs",
    "mean_dpd_obs",
    "max_dpd_def_obs",
    "months_in_arrears",
    "months_observed",
    "active_account_months",
    "n_accounts",
    "instalments_total",
    "instalments_remaining",
    "dpd_latest_month",
    "dpd_trend",
    "arrears_rate",
    "completion_ratio",
    "mean_days_late",
    "max_days_late",
    "late_payment_rate",
    "short_payment_rate",
    "min_pay_ratio",
    "n_instalments_obs",
    "income_total",
    "credit_amount",
    "annuity_amount",
    "age_years",
    "employment_years",
    "annuity_income_ratio",
]
CATEGORICAL_FEATURES = [
    "gender",
    "income_type",
    "education_type",
    "family_status",
]
BOOLEAN_FEATURES = ["currently_in_arrears", "payments_ever_short"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES

# Columns read from the aggregated table. Used by the demo app's
# upload-vertical detector, same as every other vertical's RAW_COLUMNS.
RAW_COLUMNS = [
    "SK_ID_CURR",
    "max_dpd_obs",
    "mean_dpd_obs",
    "max_dpd_def_obs",
    "months_in_arrears",
    "months_observed",
    "active_account_months",
    "n_accounts",
    "instalments_total",
    "instalments_remaining",
    "dpd_latest_month",
    "dpd_earliest_month",
    "dpd_trend",
    "arrears_rate",
    "completion_ratio",
    "mean_days_late",
    "max_days_late",
    "late_payment_rate",
    "short_payment_rate",
    "min_pay_ratio",
    "n_instalments_obs",
    "CODE_GENDER",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "age_years",
    "employment_years",
    "annuity_income_ratio",
]

TARGET_COLUMN = "entered_sma"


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
            "credit_amount": _num(row, "AMT_CREDIT"),
            "annuity_amount": _num(row, "AMT_ANNUITY"),
            "age_years": _num(row, "age_years"),
            "employment_years": _num(row, "employment_years"),
            "annuity_income_ratio": _num(row, "annuity_income_ratio"),
            "gender": row.get("CODE_GENDER"),
            "income_type": row.get("NAME_INCOME_TYPE"),
            "education_type": row.get("NAME_EDUCATION_TYPE"),
            "family_status": row.get("NAME_FAMILY_STATUS"),
        }
    )
    # bool() casts matter: these come from pandas and would otherwise be
    # numpy.bool_, which pydantic will not serialise (regression guarded by
    # tests/test_collections_vertical.py).
    latest = _num(row, "dpd_latest_month")
    min_ratio = _num(row, "min_pay_ratio")
    features["currently_in_arrears"] = bool(latest is not None and latest > 0)
    features["payments_ever_short"] = bool(min_ratio is not None and min_ratio < 0.99)
    return features


def row_to_case(row: Mapping[str, Any], index: int) -> CaseRecord:
    customer_id = row.get("SK_ID_CURR")
    entity_id = str(customer_id) if customer_id is not None else f"account-{index}"
    return CaseRecord(
        case_id=f"collections-{entity_id}",
        vertical=Vertical.COLLECTIONS,
        entity_id=entity_id,
        features=engineer_features(row),
    )
