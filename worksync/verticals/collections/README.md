# Collections / early-warning vertical

The fifth vertical, and the first one built *after* the core was frozen.
Its purpose is as much measurement as function — see
`docs/extensibility_experiment.md` for the prediction made before any code
was written, and what it actually cost.

## What it decides

Which existing loan customers are heading for trouble, so a collections
team can act before the account deteriorates. Two outcomes only:

- **approve** — no action, continue normal servicing.
- **escalate** — a human reviews the account.

There is deliberately **no auto-reject**. You do not "reject" a customer who
is already your customer, and routing someone to recovery is a consequential
act. `manager_config.yaml` encodes that by setting `grey_band_upper: 1.0`,
which makes the auto-reject branch unreachable — configuration, not a change
to the Manager Agent.

## Data

Built from Home Credit behavioural files that no other vertical uses:

| File | Rows | Used for |
|---|---|---|
| `POS_CASH_balance.csv` | 10.0M | monthly DPD, contract status, instalment counts |
| `installments_payments.csv` | 13.6M | payment punctuality and shortfalls |
| `application_train.csv` | 308k | demographics (shared with the loan vertical) |

`model/build_collections_features.py` aggregates these to **one row per
customer** — 172,225 customers, 32 columns. This aggregation step is the
only structural difference from verticals 1-4, where a source row was
already a case.

### Temporal split (the part that matters)

- **Observation window, months -12..-7** — every feature comes from here.
- **Forward window, months -6..-1** — the label comes from here, nothing else.

No feature can see the period it predicts.

The cohort also **excludes customers already 30+ days past due** in the
observation window. Early warning means predicting new deterioration;
including known delinquents would inflate AUC while being useless in
practice.

## Label

`entered_sma` — the account became 1+ days overdue during the forward
window, i.e. it entered RBI's **SMA-0** bucket. Rate 2.75% (4,737 of
172,225).

This is a regulatory category, not a proxy invented for the project:
RBI/2021-2022/125 para 3 defines SMA-0 as any amount wholly or partly
overdue up to 30 days, and para 5 applies it to all retail loans.

90+ DPD (NPA) was rejected as a target: on this cohort it is 0.16% / 275
positives — too thin to learn or evaluate honestly.

## Model

LightGBM, isotonic-calibrated, with XGBoost as a comparison baseline —
identical shape to every other vertical. **Calibrated AUC 0.7543**
(see `docs/collections_model_report.md`).

## Thresholds

This vertical's base rate is 2.75%, so a correctly calibrated model puts
almost all its mass below 0.1 — only 0.96% of cases score above 0.35. The
0.35/0.65 grey band the other four verticals use would auto-decide 99% of
cases and waste the model entirely.

`AUTO_APPROVE_BELOW = 0.0267` is set from the test-split score
distribution. At that threshold the system auto-approves **75.6%** of
accounts and sends **24.4%** to a human; **37.6%** of accounts that really
did enter SMA fall in the auto-approved group. That miss rate is the honest
cost of the threshold, and it is stated rather than hidden.

## Rules

Five rules, two regulation-backed and three internal policy — same `basis`
discipline as every other vertical.

| Rule | Basis | Source |
|---|---|---|
| `COLL-SMA-001` | regulation | RBI/2021-2022/125 para 3 & 5 (SMA-0) |
| `COLL-PARTIAL-001` | regulation | RBI/2021-2022/125 para 3 ("wholly or partly overdue") |
| `COLL-CONDUCT-001` | internal policy | context: RBI/2022-23/108 (recovery-agent conduct) |
| `COLL-AFFORD-001` | internal policy | — |
| `COLL-TREND-001` | internal policy | — |

RBI's recovery-agent conduct rules (calling hours, no harassment) are
deliberately **not** encoded: nothing in this data records how a borrower
was contacted, and a rule that cannot be evaluated is theatre.

## Running it

```bash
python -m worksync.verticals.collections.model.build_collections_features
python -m worksync.verticals.collections.model.train
python -m worksync.verticals.collections.run_samples 20
```
