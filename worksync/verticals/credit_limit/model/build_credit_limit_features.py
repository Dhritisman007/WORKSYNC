"""Builds the credit-limit-increase training table from Home Credit's
credit-card balance history, and writes it to
`data/processed/credit_limit_features.csv`.

Same two-window shape as the collections builder (and deliberately so —
whether that pattern transfers is one of the things
`docs/extensibility_experiment.md` is measuring):

* **Entity = customer (`SK_ID_CURR`).**
* **Strict temporal split.** Features from months -12..-7, label from
  months -6..-1. No feature can see the period it predicts.
* **Cohort excludes customers already 30+ days past due** in the
  observation window — those are a collections question, not a
  limit-increase question.
* **Label = max DPD >= 1 in the forward window** (RBI SMA-0 entry).

### The honest caveat on this label

The decision is "is it safe to give this cardholder a higher limit?", but
what the data records is whether they went delinquent **at their existing
limit**. The counterfactual — what would have happened had the limit been
raised — is not observable in this dataset, and no amount of modelling
recovers it. So the model answers the narrower question "is this account
heading for trouble as it stands", which is a necessary but not sufficient
condition for a limit increase. This is stated in the model report and the
vertical README rather than glossed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("worksync/data/raw/loan")
OUT_PATH = Path("worksync/data/processed/credit_limit_features.csv")

OBS_START, OBS_END = -12, -7
FWD_START, FWD_END = -6, -1
ALREADY_DELINQUENT_DPD = 30
SMA_ENTRY_DPD = 1


def _load_cards() -> pd.DataFrame:
    return pd.read_csv(
        RAW_DIR / "credit_card_balance.csv",
        usecols=[
            "SK_ID_CURR",
            "SK_ID_PREV",
            "MONTHS_BALANCE",
            "AMT_BALANCE",
            "AMT_CREDIT_LIMIT_ACTUAL",
            "AMT_DRAWINGS_ATM_CURRENT",
            "AMT_DRAWINGS_CURRENT",
            "AMT_DRAWINGS_POS_CURRENT",
            "AMT_INST_MIN_REGULARITY",
            "AMT_PAYMENT_TOTAL_CURRENT",
            "CNT_DRAWINGS_CURRENT",
            "SK_DPD",
            "SK_DPD_DEF",
        ],
        dtype={
            "SK_ID_CURR": "int32",
            "SK_ID_PREV": "int32",
            "MONTHS_BALANCE": "int16",
            "SK_DPD": "int32",
            "SK_DPD_DEF": "int32",
        },
    )


def _card_features(obs: pd.DataFrame) -> pd.DataFrame:
    obs = obs.copy()
    limit = obs.AMT_CREDIT_LIMIT_ACTUAL.replace(0, np.nan)
    obs["utilisation"] = obs.AMT_BALANCE / limit
    # Did they cover the contractual minimum this month? Months with no
    # minimum due are left out rather than counted as a miss.
    minimum = obs.AMT_INST_MIN_REGULARITY.replace(0, np.nan)
    obs["paid_minimum"] = (obs.AMT_PAYMENT_TOTAL_CURRENT >= minimum).astype("float32")
    obs.loc[minimum.isna(), "paid_minimum"] = np.nan
    # Cash advances are a well-known distress signal on a revolving card.
    obs["atm_share"] = obs.AMT_DRAWINGS_ATM_CURRENT / obs.AMT_DRAWINGS_CURRENT.replace(0, np.nan)
    obs["is_dormant_month"] = (
        (obs.AMT_BALANCE.fillna(0) == 0) & (obs.CNT_DRAWINGS_CURRENT.fillna(0) == 0)
    ).astype("int8")

    g = obs.groupby("SK_ID_CURR")
    feats = g.agg(
        mean_utilisation=("utilisation", "mean"),
        max_utilisation=("utilisation", "max"),
        current_credit_limit=("AMT_CREDIT_LIMIT_ACTUAL", "max"),
        min_credit_limit=("AMT_CREDIT_LIMIT_ACTUAL", "min"),
        mean_balance=("AMT_BALANCE", "mean"),
        max_balance=("AMT_BALANCE", "max"),
        paid_minimum_rate=("paid_minimum", "mean"),
        mean_payment=("AMT_PAYMENT_TOTAL_CURRENT", "mean"),
        total_drawings=("AMT_DRAWINGS_CURRENT", "sum"),
        mean_atm_share=("atm_share", "mean"),
        drawings_count=("CNT_DRAWINGS_CURRENT", "sum"),
        dormant_months=("is_dormant_month", "sum"),
        months_observed=("MONTHS_BALANCE", "nunique"),
        n_cards=("SK_ID_PREV", "nunique"),
        max_dpd_obs=("SK_DPD", "max"),
        mean_dpd_obs=("SK_DPD", "mean"),
    )

    # Direction of travel on utilisation: a card creeping towards its limit
    # is a different proposition from one sitting steadily at 30%.
    idx = obs.groupby("SK_ID_CURR").MONTHS_BALANCE
    latest = obs.loc[idx.transform("max") == obs.MONTHS_BALANCE]
    earliest = obs.loc[idx.transform("min") == obs.MONTHS_BALANCE]
    feats = feats.join(
        latest.groupby("SK_ID_CURR").utilisation.mean().rename("utilisation_latest")
    ).join(earliest.groupby("SK_ID_CURR").utilisation.mean().rename("utilisation_earliest"))
    feats["utilisation_trend"] = feats.utilisation_latest - feats.utilisation_earliest

    # Whether the issuer already moved the limit during the window.
    feats["limit_changed"] = (feats.current_credit_limit != feats.min_credit_limit).astype("int8")
    feats["dormant_rate"] = feats.dormant_months / feats.months_observed.clip(lower=1)
    return feats


def _demographics() -> pd.DataFrame:
    app = pd.read_csv(
        RAW_DIR / "application_train.csv",
        usecols=[
            "SK_ID_CURR",
            "AMT_INCOME_TOTAL",
            "AMT_ANNUITY",
            "DAYS_BIRTH",
            "DAYS_EMPLOYED",
            "NAME_INCOME_TYPE",
            "NAME_EDUCATION_TYPE",
            "CODE_GENDER",
        ],
    ).set_index("SK_ID_CURR")
    app["age_years"] = (-app.DAYS_BIRTH / 365.25).round(1)
    employed = app.DAYS_EMPLOYED.replace(365243, np.nan)  # "not employed" sentinel
    app["employment_years"] = (-employed / 365.25).round(1)
    return app.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])


def build() -> pd.DataFrame:
    cards = _load_cards()
    obs = cards[(cards.MONTHS_BALANCE >= OBS_START) & (cards.MONTHS_BALANCE <= OBS_END)]
    fwd = cards[(cards.MONTHS_BALANCE >= FWD_START) & (cards.MONTHS_BALANCE <= FWD_END)]

    obs_max = obs.groupby("SK_ID_CURR").SK_DPD.max()
    fwd_max = fwd.groupby("SK_ID_CURR").SK_DPD.max()

    cohort = obs_max.index.intersection(fwd_max.index)
    cohort = cohort[obs_max.loc[cohort] < ALREADY_DELINQUENT_DPD]

    table = _card_features(obs[obs.SK_ID_CURR.isin(cohort)])
    table = table.join(_demographics(), how="left")
    table["limit_increase_risk"] = (fwd_max.loc[cohort] >= SMA_ENTRY_DPD).astype("int8")

    # Credit-to-income only makes sense once both sides are present.
    table["limit_income_ratio"] = table.current_credit_limit / table.AMT_INCOME_TOTAL.replace(
        0, np.nan
    )

    table = table.loc[cohort]
    table.index.name = "SK_ID_CURR"
    return table.reset_index()


def main() -> None:
    table = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    rate = table.limit_increase_risk.mean()
    print(f"wrote {OUT_PATH}: {len(table)} cardholders, {table.shape[1]} columns")
    print(f"label (entered SMA-0 within {abs(FWD_START)} months): {rate:.4%} "
          f"({int(table.limit_increase_risk.sum())} positives)")


if __name__ == "__main__":
    main()
