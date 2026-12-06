# Credit-limit-increase vertical

The sixth vertical. Built immediately after collections, reusing its
two-window aggregation pattern — see `docs/extensibility_experiment.md`
for whether that reuse actually paid off in measured terms.

## What it decides

Whether an existing cardholder is a safe candidate for a higher limit.

**It can never approve one.** Two RBI provisions forbid it.

RBI (Digital Lending) Directions, 2025 (RBI/2025-26/36, 8 May 2025), para
7(ii) is the one that speaks to an automated increase directly: *"RE shall
ensure that there is no automatic increase in credit limit unless an
explicit request is received, evaluated and kept on record from the
borrower for such increase."* Note "request", not merely consent — the
cardholder has to ask.

RBI Credit Card and Debit Card Directions, 2022, para 11(b), under the
heading "Issue of unsolicited facilities": *"Card-issuers shall not
unilaterally upgrade credit cards and enhance credit limits."*

Only that first sentence of 11(b) is the basis for the rule. The sentence
after it — *"Explicit consent of the cardholder shall invariably be taken
whenever there is/are any change/s in terms and conditions"* — is about
changes to terms, not the enhancement. An earlier version of this file
quoted the two spliced together and cut the second off at *"shall
invariably be taken"*, which made the consent requirement look as though
it attached to the limit increase. It does not; para 7(ii) is what does.

So `CL-CONSENT-001` is an unconditional hard rule and every case escalates.
An "escalate" here means *eligible for an offer, pending the cardholder's
consent* — never *limit raised*. A test (`test_no_case_is_ever_auto_approved`)
asserts this, because if it ever fails the system is claiming authority the
regulator does not grant it.

This is the clearest instance in the project of a regulation shaping the
*architecture* rather than a threshold, and it connects directly to the
SRS's Manager Agent authority question: here the authority question is
settled by RBI, not by us.

## The model still matters

Every case escalates, but the score orders the reviewer's queue — a
cardholder scoring 0.47 is seen before one scoring 0.00. A separate test
asserts the scores are not nearly constant, since a model that cannot
decide *and* cannot rank would be decorative.

## Data

| File | Rows | Used for |
|---|---|---|
| `credit_card_balance.csv` | 3.8M | utilisation, payments, drawings, DPD |
| `application_train.csv` | 308k | demographics |

`model/build_credit_limit_features.py` aggregates to one row per
cardholder: **93,872 cardholders, 31 columns**.

Same strict temporal split as collections — features from months -12..-7,
label from months -6..-1 — and the cohort excludes cardholders already 30+
days past due, who are a collections question rather than a limit-increase
question.

## Label and its honest caveat

`limit_increase_risk` — the cardholder entered RBI SMA-0 (1+ days overdue)
during the forward window. Rate 1.97% (1,846 of 93,872).

**The caveat that matters:** delinquency is observed at the cardholder's
*existing* limit. What would have happened had the limit been raised is not
in this data and cannot be recovered from it. The model therefore answers
the narrower question "is this account heading for trouble as it stands" —
a necessary but not sufficient condition for an increase. A real deployment
would need either an experiment or a limit-increase outcome history.

## Model

LightGBM, isotonic-calibrated, XGBoost as baseline. **Calibrated AUC
0.8665** — the second-strongest of the six verticals, behind BNPL's 0.9357.
See `docs/credit_limit_model_report.md`.

## Rules

| Rule | Basis | Source |
|---|---|---|
| `CL-CONSENT-001` | regulation | Credit Card Directions 2022 para 11(b); Digital Lending Directions 2025 para 7(ii) |
| `CL-ARREARS-001` | regulation | RBI/2021-2022/125 para 3 & 5 (SMA) |
| `CL-MINPAY-001` | internal policy | — |
| `CL-EXPOSURE-001` | internal policy | context: Credit Card Directions para 6(ii) |
| `CL-DORMANT-001` | internal policy | context: Credit Card Directions para 11 |

## Running it

```bash
python -m worksync.verticals.credit_limit.model.build_credit_limit_features
python -m worksync.verticals.credit_limit.model.train
python -m worksync.verticals.credit_limit.run_samples 20
```
