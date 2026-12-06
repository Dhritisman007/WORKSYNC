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

Section 2 above has not been edited since it was committed (`ed298a8`,
before any implementation existed) — `git log -p` on this file shows that.

### Lines of code

| Component | V5 predicted | V5 actual | V6 predicted | V6 actual |
|---|---|---|---|---|
| `adapter.py` | 170 | 175 | 150 | 136 |
| `build_*_features.py` | 120 | **219** | 100 | **171** |
| `model/train.py` | 230 | 275 | 230 | 274 |
| `model/risk_model.py` | 86 | 88 | 86 | 88 |
| `rules.yaml` | 95 | 115 | 85 | 125 |
| `manager_config.yaml` | 7 | 22 | 7 | 22 |
| `run_samples.py` | 72 | 73 | 72 | 73 |
| **Vertical subtotal** | 780 | **967** | 730 | **889** |
| tests | 150 | 176 | 150 | 172 |
| app wiring | 30 | **90** | 30 | 25 |
| **Total** | **960** | **1,233** | **910** | **1,086** |

**Combined: predicted 1,870, actual 2,319 — 24% over.**

Where the estimate went wrong, in order of size:

1. **The aggregation scripts were ~75% bigger than predicted** (219 and 171
   vs 120 and 100). Turning a time series into one row per entity needs
   more care than the loan vertical's `build_bureau_features.py` precedent
   suggested: window constants, cohort exclusion, trend features computed
   from first-vs-last month, and sentinel handling.
2. **V5's app wiring came in at 3x** (90 vs 30), entirely because of the
   detector regression described in finding 4 below. V6's wiring was 25 —
   under the estimate — because that fix was already in place.
3. **`manager_config.yaml` tripled** (22 vs 7) — but only in comments. Both
   new verticals needed their threshold choices explained, where the first
   four could inherit a shared default silently.

### `core/` changes

| | Predicted | Actual |
|---|---|---|
| `Vertical` enum | 2 lines | **2 lines** |
| Everything else in `core/` | 0 | **0** |

Exactly as predicted. `git diff ed298a8 -- worksync/core/` is two added
enum members and nothing else. The agents, orchestrator, rule engine, audit
log and schemas were not touched by either vertical.

### Time

| | Predicted | Actual |
|---|---|---|
| Vertical 5 | 2h 00m | 23 min |
| Vertical 6 | 1h 35m | 8 min |
| **Combined** | **3h 35m** | **31 min** |

**This number should be treated with suspicion, and it is the weakest
measurement here.** It is wall-clock for a single agent working
continuously with four finished verticals available as templates and no
time spent learning the codebase, reading documentation, or being
interrupted. It is not an estimate of what a team member would take, and it
should not be reported as one. The LOC figures transfer; the time figure
does not.

What the time *does* legitimately show is the **relative** cost of the
second vertical against the first: 8 minutes against 23, with the same
tooling and the same person. The prediction that V6 would be cheaper
because V5's aggregation pattern would transfer was correct, and the
transfer was larger than predicted (65% cheaper, where ~20% was expected).

---

## 4. Findings

### 1. The central claim survives, with one correction to its wording

Two verticals that were not anticipated when the core was designed — a
different entity type (existing account, not new applicant), a different
input shape (time series, not row), and a different decision semantics (no
adverse action) — were added with **two lines changed in `core/`**, both of
them enum members.

But "the core needs no change" is not quite true, and the project should
stop saying it. `Vertical` is a **closed enum**, so every new vertical
requires an edit to `core/schemas/models.py`. The accurate claim is:

> The core needs no *structural* change. The agents, orchestrator, rule
> engine and audit log are untouched; the only edit is registering the new
> vertical's name in a closed enum.

That is still a strong claim. It is just a defensible one.

### 2. The predicted strain appeared — and was absorbed by config

The prediction named one risk: that collections wants *monitor /
restructure / escalate* while `DecisionOutcome` offers *approve / reject /
escalate*.

The strain was real, and it turned out to affect **both** new verticals, not
just collections. Neither has a sensible automated adverse action — you do
not "reject" an existing customer, and RBI forbids unilaterally raising a
credit limit. But it needed no code change: setting `grey_band_upper: 1.0`
makes the auto-reject branch unreachable, which is a one-line config
expression of a real policy difference. Both verticals have a test
asserting no case can come back as `reject`.

So the prediction was right that there would be semantic strain and wrong
that it would be expensive. The `approve | reject | escalate` vocabulary is
more general than it looks, because a vertical can decline to use part of
it.

### 3. Threshold defaults do not transfer across base rates (not predicted)

This was missed entirely in the prediction, and it is the most useful
finding for the Decision Science workstream.

The first four verticals all use a 0.35/0.65 grey band. Both new verticals
have base rates near 2%, so a *correctly calibrated* model puts almost all
its mass below 0.1. On collections, only **0.96%** of test cases score above
0.35 at all — the inherited band would auto-decide 99% of cases and discard
the model's entire ranking ability (AUC 0.754).

The fix is config, not code: derive the threshold from the vertical's own
score distribution. But it means the project's shorthand for adding a
vertical — *"retrain a model and author a rule set"* — **understates the
work**. The honest version is *"retrain a model, author a rule set, and
re-derive the decision thresholds from the new score distribution"*.

The related weakness the eight-week plan already suspected is confirmed:
`confidence_band()` computes confidence from the score with a fixed ±0.15
margin, which spans the entire score range of a low-base-rate vertical and
labels everything "high". Both new verticals needed their own
`confidence_band`.

### 4. Shared source data broke an assumption nothing had tested (not predicted)

Verticals 1-4 were built from four unrelated datasets, so their raw-column
schemas happened to be **disjoint**. The upload detector relied on that
without anyone noticing, because nothing had ever violated it.

Collections is derived from the same Home Credit source as the loan
vertical and legitimately shares eight application-level columns. That made
a clean loan file score 25-vs-8 against collections, tripping the runner-up
ratio and reporting **"ambiguous" for a file that is obviously a loan
file** — a direct regression of behaviour the project had deliberately
built.

The fix was a genuine algorithmic change (weight columns by whether they
are distinctive to one vertical; shared columns still count towards data
completeness but not towards identity) — 90 lines, in `app/`, not `core/`.
Adding the sixth vertical then pushed the shared-column count from 9 to 13
and invalidated one of the tests written for the fifth, which is a fair
illustration of why this needed a principled fix rather than a patch.

**This is the finding worth leading with in the write-up.** It is the one
place where the architecture's generality claim was actually tested by
surprise and came back with a real defect, in a component nobody expected
to be coupled to the choice of vertical.

### 5. The models are not weaker for being new

| Vertical | Calibrated AUC | Data |
|---|---|---|
| BNPL | 0.9357 | real |
| **Credit limit (new)** | **0.8665** | real |
| Insurance | 0.7909 | real |
| Loan | 0.7616 | real |
| **Collections (new)** | **0.7543** | real |
| KYC/AML | 0.7103 | synthetic |

Both new verticals sit mid-table on real data with strict temporal splits
and regulatory labels (RBI SMA-0), which is a stronger evidential basis
than the KYC/AML vertical's synthetic label.

### 6. A regulation shaped the architecture, not just a threshold

The credit-limit vertical cannot auto-approve anything: RBI's Credit Card
Directions 2022 para 11(b) forbids a unilateral limit increase, so
`CL-CONSENT-001` is an unconditional hard rule and 100% of cases escalate.
The score still runs and still ranks the reviewer's queue — a test asserts
the scores are not near-constant, since a model that can neither decide nor
rank would be decorative.

This is the project's cleanest example of the Manager Agent authority
question being settled by the regulator rather than by the team, and it is
worth raising in the viva against `docs/manager_authority.md`.

---

## 5. Postscript: Phase 7 added to `core/`, on a different axis

Phase 7 (security hardening) added two new modules to `core/`:
`integrity.py` and `input_guard.py`, plus two fields on `AuditEntry` and one
on `RuleSet`. That is a far larger change to `core/` than either new vertical
required, and it would be dishonest to leave this document implying the core
had stopped changing.

The distinction that keeps the central claim intact is **which axis the
change lies on**. The claim this experiment tested is specifically:

> adding a **vertical** requires no structural change to `core/`.

That still holds, and Phase 7 did not weaken it — it is evidence for a
related property. The new modules are **vertical-agnostic**: `integrity.py`
hashes files without knowing what is in them, and `input_guard.py` compares
against bounds supplied per vertical as a sealed artifact. Neither branches
on `vertical`, so `test_core_has_no_vertical_specific_branching` passes
unchanged. Both were written once and all six verticals picked them up by
construction.

What that demonstrates is the *other* half of the architecture's value, which
this experiment was not designed to measure and which is arguably the more
useful half for a report:

- **A cross-cutting change is also paid for once.** Artifact verification was
  one 200-line module plus a one-line change to each vertical's loader. In a
  per-vertical-pipeline design it would have been six separate
  implementations, and the realistic outcome of that is that two of them
  drift or get skipped.
- **The guard needed no change to the decision logic at all.** It works by
  setting a confidence band the Manager already escalates on. A shared,
  explicit precedence order turned out to be extensible in a way nobody
  designed for, which is the most interesting single result of Phase 7.

One prediction this document got wrong by omission, worth recording: it
framed core stability purely as *resistance to change*. Phase 7 shows the
property that actually paid off was *change happening in one place* — the
same structure, measured from the other direction.

The honest summary of both phases together: adding a vertical cost 2 lines of
`core/`; adding a security control to every vertical cost 2 new core modules
and 6 one-line call-site edits. Neither number is zero, and both are small
because the same boundary holds in both directions.
