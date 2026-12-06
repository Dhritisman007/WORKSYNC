# WorkSync.AI

A reusable four-agent framework for automated risk scoring, regulatory
compliance checking, decisioning and audit logging, reused across six BFSI
verticals: loan approval, KYC/AML onboarding, credit card/BNPL decisioning,
insurance claims, collections / early warning, and credit-limit increases.

**Core claim:** the same Compliance, Manager and Audit agents run every
vertical unchanged. Adding a vertical needs a new data adapter, model, rule
set and config file under `worksync/verticals/<name>/`, plus one line
registering it in the `Vertical` enum — that enum is closed, so the claim is
"no *structural* change to the core", not "no change at all".

Verticals 5 and 6 were built after the core was frozen, specifically to test
that claim against a prediction written beforehand. See
`worksync/docs/extensibility_experiment.md` for what was predicted, what it
actually cost, and the two assumptions it broke.

See `worksync/docs/manager_authority.md` for the Manager Agent's decision
authority, `worksync/docs/security_model.md` for the threat model and what is
*not* defended, and `CHANGELOG.md` for the log of design decisions.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
pytest worksync/tests -q
```

## Demo

```bash
streamlit run worksync/app/streamlit_app.py
```

A multi-page BFSI decisioning console:

- **Overview** — real KPIs (total cases, outcome mix, avg. risk, avg.
  decision time) computed from the actual audit logs, plus the four-agent
  pipeline diagram.
- **Cases → Case Submission** — pick a vertical, provide case data (sample
  dataset or upload your own raw CSV/JSON — the vertical is auto-detected
  from the column headers), validate, and run it through the live pipeline.
  Results show a decision verdict, a plain-English "why this decision"
  explanation, risk/SHAP, compliance flags, a timeline, and the audit trail.
- **Governance → Reviewer Queue** — escalated cases awaiting a human, and
  the only page that writes anything. Shows why the Manager escalated, the
  model's attributions, the compliance flags, and a warning when the input
  guard fired and the score is an extrapolation. Recording a decision
  appends a new hash-chained entry; the original decision is never edited.
- **Governance → Audit Explorer** — search the persisted, hash-chained
  audit log for any vertical, reopen any past case's full detail (even
  across app restarts), verify the chain, and replay a case.
- **Governance → Rule Sets** — each vertical's real compliance rules, with
  severity and verification status.
- **Governance → Models & Bands** — real training metrics (AUC, KS, Brier,
  precision/recall) from each vertical's last model run, and the Manager
  agent's decision-threshold bands.
- **System → Agent Health** — real status of each vertical's pipeline
  components (data, model, rules, audit log) — this project has no
  separate API/database to monitor, so this reports what's actually
  loaded, not simulated infrastructure.

Needs each vertical's data + trained model artifacts in place first (see
`worksync/verticals/<x>/README.md`).

## Security

`worksync/docs/security_model.md` is the full write-up. In brief:

- **Model artifacts are sealed.** `joblib` uses pickle, so loading a model
  executes code; every artifact is verified against a SHA-256 manifest before
  it is unpickled. The manifest lives *outside* the gitignored artifact
  directory and so is tracked in git — that, rather than the hashing, is what
  gives it force.
- **Inputs are bounds-checked** against each model's own training data, since
  type validation does not catch `income_total = 1e20` and trees do not
  extrapolate. An out-of-distribution input yields confidence band
  `unreliable_input`, which the Manager's existing rules already escalate.
- **Audit entries bind content digests**, not just version strings, so a
  decision names the exact rules and artifacts that produced it.
- **Escalations reach a human.** The Reviewer Queue page is where escalated
  cases are resolved. The queue is *derived* from the audit log rather than
  stored, and a review is *appended* beside the Manager's decision rather
  than replacing it — so "the model escalated and a human approved" stays
  visible, which is the signal that a threshold or rule needs attention.
- **Gaming resistance is measured, not asserted** — see
  `worksync/docs/gaming_sensitivity_report.md`.

Verify:

```bash
python -m worksync.tools.seal_artifacts --check
```

```bash
python -m pytest worksync/tests/test_security.py -v
```

Retraining or rebuilding bounds re-seals automatically; commit the resulting
`artifacts.sha256` diff.

```bash
python -m worksync.tools.fit_input_bounds
```

## Deploying

The app runs on Streamlit Community Cloud from this repository, with nothing
to build:

1. Push to GitHub (`master`).
2. At [share.streamlit.io](https://share.streamlit.io), **Create app** → pick
   this repo and branch → main file `worksync/app/streamlit_app.py`.
3. In **Advanced settings → Secrets**, add:

   ```toml
   read_only = true
   ```

4. Deploy.

### What ships, and what does not

| | in git | why |
|---|---|---|
| Model artifacts (21 MB) | **yes** | a hosted instance cannot train — the training data does not ship |
| `artifacts.sha256` manifests | yes | the integrity anchor; `--check` must still pass on the deployed tree |
| Held-out data slices (3.5 MB) | yes | so Case Submission has rows to pick; see above |
| Six demo audit logs (1.4 MB) | yes | a fresh instance shows a real, verifiable hash chain rather than an empty one |
| The six source datasets (2.7 GB) | no | far past any free tier; the app falls back to the slices |

`requirements.txt` is **pinned exactly**, not floated: the committed models
are pickles, and unpickling a scikit-learn or LightGBM estimator under a
different version warns or fails. A test asserts the pins stay exact.

### `read_only = true` is not optional on a public URL

The Reviewer Queue is the only page that writes, and the app has no login, so
`reviewed_by` is an unverified free-text claim. Without this flag anyone with
the link can sign off escalated cases and override hard compliance flags
under any name. With it the queue still renders — detail view, override
warnings, history — and simply refuses decisions. Work the queue locally.

Set it via Streamlit secrets as above, or `WORKSYNC_READ_ONLY=1` in the
environment. It defaults to **off**, so local development is unaffected.

### Or on Render

`render.yaml` is a Blueprint with the same settings: **New → Blueprint** →
point it at this repo. The free plan spins the instance down when idle, so
the first request after a quiet period takes ~30–60 s to wake, and 512 MB is
tight once LightGBM, SHAP and pandas are all resident — if the instance is
OOM-killed while browsing several verticals, that limit is the reason.

### Rebuilding the committed slices

```bash
python -m worksync.tools.make_demo_slices
```

## Held-out data only

The per-vertical demo scripts score **only rows held out of training**:

```bash
python -m worksync.verticals.loan.run_samples 20
```

`worksync/tools/holdout.py` reproduces each `train.py` split from the labels
alone (scikit-learn's stratified shuffle never inspects `X`, which
`tests/test_holdout.py` asserts per vertical) and checks the result against
the row count and seed recorded in the sealed `metadata.json`. If the source
data or the split parameters have changed since training, it raises rather
than handing back rows the model may have been fitted on.

This replaced whole-dataset sampling, which had been putting ~80% training
rows into every demo.

## How much human review is necessary

38% of cases escalate. `worksync/tools/review_load.py` classifies every
escalation in the audit log by **who can change it**: 64% is mandated by RBI
or IRDAI, 27% is one internal policy rule, and 9% comes from the model. So a
better model can address at most 9% of the queue.

`worksync/tools/threshold_study.py` then measures what the current policy
already auto-approves without a human — 67.0% of loan defaulters, 91.9% of
insurance fraud — which says the score thresholds are **loose**, not tight.
Shrinking the queue by loosening them further would be a bad trade.

What the measurement does support is **triage**: the queue is ordered by
score, and working only its first half reaches 98% of insurance fraud and
97% of risky credit-limit accounts. credit_limit is the clearest case —
RBI forbids skipping any of those reviews, but the top 25% of that queue
holds 82% of the risk, so a mandated review can be *sequenced* even when it
cannot be waived.

```bash
python -m worksync.tools.review_load
```

```bash
python -m worksync.tools.threshold_study
```

Reports land in `worksync/docs/review_load_report.md` and
`worksync/docs/threshold_study_report.md`.

## Project report

See `worksync/docs/project_writeup.md` for the full write-up and
`worksync/docs/parity_report.md` for the structural-parity evidence.

## Status

- Phase 1 (lock the contract): schemas, JSON Schema exports, the Manager
  authority doc (default proposal, pending mentor sign-off), and the
  `BaseAgent` interface.
- Phase 2 (shared core): YAML rule engine, hash-chained Audit Agent (with
  `verify_chain()` and `replay()`), config-driven Manager Agent, the
  orchestrator, and a dummy-vertical pipeline test proving the pipeline runs
  end to end and that audit-log tampering is detected.
- Phase 3 (loan reference vertical): Home Credit adapter, calibrated
  LightGBM (+ XGBoost baseline) with SHAP, RBI/KYC rules (citations
  checked against the official text, or marked internal policy), decision bands, and 20 real sample cases run end to end. See
  `worksync/verticals/loan/README.md` and `worksync/docs/loan_model_report.md`.
- Phase 4a (KYC/AML vertical): seeded synthetic identity + PEP/sanctions
  data, calibrated LightGBM (+ XGBoost baseline) with SHAP, AML/KYC rules
  citing the RBI KYC Master Direction (sanctions/PEP hard flags), and 20 sample cases
  (including forced sanctions/PEP hits) run end to end through the
  unchanged core agents. See `worksync/verticals/kyc_aml/README.md` and
  `worksync/docs/kyc_aml_model_report.md`.
- Phase 4b (credit card/BNPL vertical): Kaggle Credit Card Fraud Detection
  dataset, calibrated LightGBM (+ XGBoost baseline) with SHAP, an
  amount-only ruleset (no invented meaning for anonymized PCA features),
  and 20 sample cases (including 2 forced known-fraud rows) run end to end.
  See `worksync/verticals/bnpl/README.md` and `worksync/docs/bnpl_model_report.md`.
- Phase 4c (insurance claims vertical): Kaggle Vehicle Insurance Claim
  Fraud Detection dataset, calibrated LightGBM (+ XGBoost baseline) with
  SHAP, 5 claims rules (4 Red Flag Indicators under
  IRDAI's 2025 Fraud Monitoring Guidelines, 1 internal policy) (early-claim timing,
  high value, address change, past claims, missing evidence), and 20
  sample cases (including 2 forced known-fraud rows) run end to end. All
  four BFSI verticals are now built on the same unchanged core agents. See
  `worksync/verticals/insurance/README.md` and
  `worksync/docs/insurance_model_report.md`.
- Phase 5 (parity + demo): automated structural-parity test
  (`tests/test_parity.py`, 9 tests) proving `core/` never branches per
  vertical, `docs/parity_report.md`, a Streamlit demo app
  (`app/streamlit_app.py`), and the project write-up
  (`docs/project_writeup.md`). **Project complete — all 5 phases built.**

See `CHANGELOG.md` for the reasoning behind each decision.

Model artifacts and raw data are gitignored (see `worksync/verticals/loan/README.md`
for how to regenerate them).
