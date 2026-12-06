"""Builds the collections / early-warning training table from the Home
Credit behavioural files, and writes it to
`data/processed/collections_features.csv`.

Unlike verticals 1-4, the input here is not one row per case: it is a
repayment time series per customer (10.0M POS/cash balance rows and 13.6M
instalment rows). This script is the aggregation step that turns that into
one row per customer, which is what the shared CaseRecord expects.

Design decisions, all of which are visible in the code below:

* **Entity = customer (`SK_ID_CURR`), not account (`SK_ID_PREV`).** Retail
  early-warning is run at customer level — a customer current on one loan
  and slipping on another is one risk, not two — and it lets the adapter
  reuse the demographic fields the loan vertical already engineers.

* **Strict temporal split.** Features come only from the observation window
  (months -12..-7); the label comes only from the forward window
  (months -6..-1). No feature can see the period it is predicting. This is
  the leakage control that matters most here, and it is why the windows are
  constants at the top of the file rather than inline numbers.

* **Cohort excludes customers already 30+ days past due** in the
  observation window. Early warning means predicting *new* deterioration;
  including accounts that are already deeply delinquent would make the
  label partly a restatement of the features, and would inflate AUC while
  being useless in practice (collections already knows about those).

* **Label = max DPD >= 1 in the forward window**, i.e. the account enters
  RBI's SMA-0 bucket (1-30 days overdue), the formal early-warning trigger
  under the IRAC norms. Deliberately not 90+ DPD (NPA): on this cohort that
  is 0.16% / 275 positives, too thin to learn or evaluate honestly. SMA-0
  entry gives 2.75% / 4,737 positives and is the decision collections
  actually makes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("worksync/data/raw/loan")
OUT_PATH = Path("worksync/data/processed/collections_features.csv")

OBS_START, OBS_END = -12, -7  # observation window (features)
FWD_START, FWD_END = -6, -1  # forward window (label only)
ALREADY_DELINQUENT_DPD = 30  # excluded from the cohort
SMA_ENTRY_DPD = 1  # RBI SMA-0: 1-30 days overdue

# DAYS_INSTALMENT is in days-before-application; convert the month window.
OBS_DAYS_MIN, OBS_DAYS_MAX = OBS_START * 30, OBS_END * 30


def _load_pos() -> pd.DataFrame:
    return pd.read_csv(
        RAW_DIR / "POS_CASH_balance.csv",
        usecols=[
            "SK_ID_CURR",
            "SK_ID_PREV",
            "MONTHS_BALANCE",
            "SK_DPD",
            "SK_DPD_DEF",
            "CNT_INSTALMENT",
            "CNT_INSTALMENT_FUTURE",
            "NAME_CONTRACT_STATUS",
        ],
        dtype={
            "SK_ID_CURR": "int32",
            "SK_ID_PREV": "int32",
            "MONTHS_BALANCE": "int16",
            "SK_DPD": "int32",
            "SK_DPD_DEF": "int32",
            "CNT_INSTALMENT": "float32",
            "CNT_INSTALMENT_FUTURE": "float32",
        },
    )


def _pos_features(obs: pd.DataFrame) -> pd.DataFrame:
    """Repayment-behaviour features from the POS/cash balance history."""
    obs = obs.assign(
        dpd_flag=(obs.SK_DPD > 0).astype("int8"),
        is_active=(obs.NAME_CONTRACT_STATUS == "Active").astype("int8"),
    )
    g = obs.groupby("SK_ID_CURR")
    feats = g.agg(
        max_dpd_obs=("SK_DPD", "max"),
        mean_dpd_obs=("SK_DPD", "mean"),
        max_dpd_def_obs=("SK_DPD_DEF", "max"),
        months_in_arrears=("dpd_flag", "sum"),
        months_observed=("MONTHS_BALANCE", "nunique"),
        active_account_months=("is_active", "sum"),
        n_accounts=("SK_ID_PREV", "nunique"),
        instalments_total=("CNT_INSTALMENT", "max"),
        instalments_remaining=("CNT_INSTALMENT_FUTURE", "min"),
    )

    # Direction of travel: DPD in the most recent observed month minus the
    # earliest. A rising figure is the early-warning signal collections
    # cares about, and a single max would hide it.
    idx = obs.groupby("SK_ID_CURR").MONTHS_BALANCE
    latest = obs.loc[idx.transform("max") == obs.MONTHS_BALANCE]
    earliest = obs.loc[idx.transform("min") == obs.MONTHS_BALANCE]
    latest_dpd = latest.groupby("SK_ID_CURR").SK_DPD.max().rename("dpd_latest_month")
    earliest_dpd = earliest.groupby("SK_ID_CURR").SK_DPD.max().rename("dpd_earliest_month")
    feats = feats.join(latest_dpd).join(earliest_dpd)
    feats["dpd_trend"] = feats.dpd_latest_month - feats.dpd_earliest_month

    feats["arrears_rate"] = feats.months_in_arrears / feats.months_observed.clip(lower=1)
    feats["completion_ratio"] = 1 - (
        feats.instalments_remaining / feats.instalments_total.replace(0, np.nan)
    )
    return feats


def _instalment_features() -> pd.DataFrame:
    """Payment-punctuality features, restricted to the same window."""
    inst = pd.read_csv(
        RAW_DIR / "installments_payments.csv",
        usecols=[
            "SK_ID_CURR",
            "DAYS_INSTALMENT",
            "DAYS_ENTRY_PAYMENT",
            "AMT_INSTALMENT",
            "AMT_PAYMENT",
        ],
        dtype={
            "SK_ID_CURR": "int32",
            "DAYS_INSTALMENT": "float32",
            "DAYS_ENTRY_PAYMENT": "float32",
            "AMT_INSTALMENT": "float32",
            "AMT_PAYMENT": "float32",
        },
    )
    inst = inst[
        (inst.DAYS_INSTALMENT >= OBS_DAYS_MIN) & (inst.DAYS_INSTALMENT <= OBS_DAYS_MAX)
    ].copy()

    # Positive = paid late. A missing payment date means no payment was
    # recorded, which is left as NaN rather than imputed to 0 (that would
    # read as "paid exactly on time", the opposite of the truth).
    inst["days_late"] = inst.DAYS_ENTRY_PAYMENT - inst.DAYS_INSTALMENT
    inst["pay_ratio"] = inst.AMT_PAYMENT / inst.AMT_INSTALMENT.replace(0, np.nan)
    inst["is_late"] = (inst.days_late > 0).astype("int8")
    inst["is_short"] = (inst.pay_ratio < 0.99).astype("int8")

    g = inst.groupby("SK_ID_CURR")
    return g.agg(
        mean_days_late=("days_late", "mean"),
        max_days_late=("days_late", "max"),
        late_payment_rate=("is_late", "mean"),
        short_payment_rate=("is_short", "mean"),
        min_pay_ratio=("pay_ratio", "min"),
        n_instalments_obs=("days_late", "size"),
    )


def _demographics() -> pd.DataFrame:
    """A few application-level fields, so the model sees who the customer
    is and not only how they have been paying."""
    app = pd.read_csv(
        RAW_DIR / "application_train.csv",
        usecols=[
            "SK_ID_CURR",
            "AMT_INCOME_TOTAL",
            "AMT_CREDIT",
            "AMT_ANNUITY",
            "DAYS_BIRTH",
            "DAYS_EMPLOYED",
            "NAME_INCOME_TYPE",
            "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS",
            "CODE_GENDER",
        ],
    ).set_index("SK_ID_CURR")
    app["age_years"] = (-app.DAYS_BIRTH / 365.25).round(1)
    # 365243 is Home Credit's "not employed" sentinel, not 1000 years.
    employed = app.DAYS_EMPLOYED.replace(365243, np.nan)
    app["employment_years"] = (-employed / 365.25).round(1)
    app["annuity_income_ratio"] = app.AMT_ANNUITY / app.AMT_INCOME_TOTAL.replace(0, np.nan)
    return app.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])


def build() -> pd.DataFrame:
    pos = _load_pos()
    obs = pos[(pos.MONTHS_BALANCE >= OBS_START) & (pos.MONTHS_BALANCE <= OBS_END)]
    fwd = pos[(pos.MONTHS_BALANCE >= FWD_START) & (pos.MONTHS_BALANCE <= FWD_END)]

    obs_max = obs.groupby("SK_ID_CURR").SK_DPD.max()
    fwd_max = fwd.groupby("SK_ID_CURR").SK_DPD.max()

    # Cohort: present in both windows, and not already seriously delinquent.
    cohort = obs_max.index.intersection(fwd_max.index)
    cohort = cohort[obs_max.loc[cohort] < ALREADY_DELINQUENT_DPD]

    table = _pos_features(obs[obs.SK_ID_CURR.isin(cohort)])
    table = table.join(_instalment_features(), how="left")
    table = table.join(_demographics(), how="left")
    table["entered_sma"] = (fwd_max.loc[cohort] >= SMA_ENTRY_DPD).astype("int8")

    table = table.loc[cohort]
    table.index.name = "SK_ID_CURR"
    return table.reset_index()


def main() -> None:
    table = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    rate = table.entered_sma.mean()
    print(f"wrote {OUT_PATH}: {len(table)} customers, {table.shape[1]} columns")
    print(f"label (entered SMA-0 within {abs(FWD_START)} months): {rate:.4%} "
          f"({int(table.entered_sma.sum())} positives)")


if __name__ == "__main__":
    main()
