# Extensibility experiment — what does a fifth and sixth vertical actually cost?

The project's central claim is that the four-agent core is vertical-agnostic:
adding a BFSI vertical should mean *retraining a model and authoring a rule
set*, not building a pipeline. Verticals 1–4 were built alongside the core,
so they can't test that claim — the core was still moving while they were
written.

Verticals 5 and 6 are the actual test. The core has been frozen since
2026-10-06 (commit `df80040`), four verticals are in production use, and
nothing about collections or credit-limit decisioning was anticipated when
the core was designed.

**The result worth reporting is the prediction versus the actual**, not the
verticals themselves. So the prediction is written below *before* any
implementation code is written, and is not edited afterwards.

---

## 1. What is being built

| # | Vertical | Decision | Data (already on disk) | Label |
|---|---|---|---|---|
| 5 | **Collections / early warning** | Which active loan accounts are heading for default — monitor, restructure or escalate | `POS_CASH_balance.csv` (10.0M rows), `installments_payments.csv` (13.6M rows) | Account reaches 30+ days past due in the forward window |
| 6 | **Credit limit increase** | Should an existing cardholder get a higher limit | `credit_card_balance.csv` (3.8M rows) | Account goes delinquent after the observation window |

Both use **real** Home Credit data, with real outcome labels. Neither uses
synthetic labels (unlike the KYC/AML vertical, whose metrics only test
pipeline correctness).

Both also finally consume the four Home Credit files that every previous
write-up lists as an unused limitation.

### Why these two are a fair test

They are genuinely unlike the existing four in ways that could break the core:

- **The entity is not an applicant.** Verticals 1–4 all score a *new*
  application. These score an *existing account* that already has a
  repayment history. If the core's `CaseRecord` only fits applicants, this
  is where it shows.
- **The input is a time series, not a row.** Every existing vertical starts
  from one row per case. These start from many rows per account, which must
  be aggregated into features first.
- **The decision is not approve/reject.** Collections wants monitor /
  restructure / escalate. If `DecisionOutcome` can't express that, the core
  needs a change — and that is a finding, not a failure to hide.

---

## 2. Prediction (written 2026-12-06 12:08, before any implementation code)

Baseline — lines of code in each existing vertical (`.py` + `.yaml`,
excluding tests and docs):

| Vertical | LOC |
|---|---|
| loan (most complex, includes a bureau aggregation script) | 847 |
| kyc_aml (includes a synthetic data generator) | 718 |
| insurance | 701 |
| bnpl (simplest — amount-only rules) | 466 |

### Predicted lines of code

| Component | Vertical 5 | Vertical 6 | Reasoning |
|---|---|---|---|
| `adapter.py` | 170 | 150 | Insurance is 197 but spends ~50 lines on bucket-midpoint dicts these don't need |
| `model/build_*_features.py` | 120 | 100 | Aggregation over 10M / 3.8M rows; loan's `build_bureau_features.py` is the precedent |
| `model/train.py` | 230 | 230 | Near-copy of the existing trainer |
| `model/risk_model.py` | 86 | 86 | Near-copy |
| `rules.yaml` | 95 | 85 | ~5 rules each, same citation discipline |
| `manager_config.yaml` | 7 | 7 | Identical shape |
| `run_samples.py` | 72 | 72 | Near-copy |
| **Vertical subtotal** | **780** | **730** | |
| tests | 150 | 150 | Insurance has 161 |
| app wiring (`pipeline.py` spec + registry) | 30 | 30 | |
| **Total new** | **960** | **910** | |

**Predicted combined total: ~1,870 lines.**

### Predicted changes to `core/`

This is the part the claim actually rests on.

1. **`Vertical` enum — 1 line each.** `core/schemas/models.py` holds a
   closed enum of vertical names. Already confirmed by reading the file.
   This is a real, if trivial, core change, and the claim should be stated
   as "no *structural* change" rather than "no change at all".
2. **Everything else in `core/`: zero lines.** Predicting that the agents,
   the orchestrator, the rule engine and the audit log need no edit.

**Predicted risk — where I expect to be wrong:** the collections decision
vocabulary. `DecisionOutcome` is `approve | reject | escalate`. Collections
naturally wants *monitor / restructure / escalate*. Prediction: this maps
onto the existing three without a core change (monitor ≈ approve,
restructure ≈ reject-the-status-quo), but it will feel forced, and that
semantic strain is worth reporting even if no code changes.

### Predicted time

| Phase | Vertical 5 | Vertical 6 |
|---|---|---|
| Feature aggregation + label design | 40 min | 30 min |
| Adapter + rules | 30 min | 25 min |
| Training + calibration run | 25 min | 20 min |
| Tests + app wiring | 25 min | 20 min |
| **Total** | **2h 0m** | **1h 35m** |

**Predicted combined time: ~3h 35m.**

Vertical 6 is predicted faster because the aggregation pattern will already
exist from vertical 5 — if that transfer does not happen, the prediction is
wrong in an interesting way.

---

## 3. Actual

*To be filled in from measurement after each vertical is complete. Not
edited retrospectively — if the prediction was wrong, the gap is the
finding.*

| | Predicted | Actual | Gap |
|---|---|---|---|
| Vertical 5 LOC | 960 | — | — |
| Vertical 6 LOC | 910 | — | — |
| Vertical 5 time | 2h 00m | — | — |
| Vertical 6 time | 1h 35m | — | — |
| `core/` lines changed | 2 (enum only) | — | — |

## 4. Findings

*To be written after measurement.*
