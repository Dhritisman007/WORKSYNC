# Changelog

Design decisions and their reasons, logged as we go, for the project report.

## Phase 11a — two verticals were unreachable from the demo (2026-12-06)

Spotted on the deployed app: Case Submission offered four verticals, not
six.

- **`zip(st.columns(4), VERTICALS.keys())` silently truncated.** `zip` stops
  at the shorter argument, so when collections and credit_limit were added
  as verticals 5 and 6 they vanished from the only page that can submit a
  case. Both were wired up correctly and still appeared on Overview, Models
  & Bands and the Reviewer Queue, so nothing looked broken — the page simply
  rendered four cards and gave no hint that two were missing. Replaced with
  a grid that chunks over *all* the keys, so a seventh vertical needs no
  change here.
- **The test renders the page and counts the picker buttons**, because
  reading the code is exactly what missed this for two whole phases. It was
  mutation-checked by truncating the list again, and fails with
  `missing: ['collections', 'credit_limit']`.
- Worth noting how it was found: not by the 277 tests, and not by review —
  by looking at the running app. Every automated check passed throughout.

## Phase 11 — making it deployable (2026-12-06)

Deployment turned out to be mostly a question about what the repository is
allowed to contain, and two of the answers cost something real.

- **The models are now tracked, and that weakens a stated property.** A
  hosted instance cannot train: the training data is 2.7 GB that does not
  ship. So the 21 MB of artifacts had to be committed — which means the
  manifest no longer sits *outside* the gitignored directory it seals. The
  original claim was "the anchor is somewhere the artifact's author cannot
  quietly write"; it is now "the anchor and the artifact must be falsified
  together, in public". Still not silent, still caught by `--check`, but
  weaker. Recorded in `security_model.md` §2 as a deliberate trade rather
  than quietly left to read as though nothing changed.
- **Committed held-out slices, 3.5 MB for six verticals.** Without sample
  rows the deployed Case Submission page is dead and only file upload works.
  The slices come from the held-out split for the same reason the demos do:
  the deployed app is the version most people will actually see, so the
  numbers on screen should not come from training rows.
- **The slices preserve the source row index, and this is not cosmetic.**
  Several adapters name a case after its row position (`bnpl-txn-<index>`).
  A renumbered slice would make `bnpl-txn-5` in the deployed app a
  *different transaction* from the `bnpl-txn-5` already in the committed
  audit log — the log would read as though it held two contradictory records
  for one case id, and `replay()` would report a mismatch that was really an
  id collision. So slices carry a `_source_row` column that
  `load_data` restores as the index. Verified: the same source row yields
  the same case id from the slice and from the full dataset.
- **`read_only` mode, because the Reviewer Queue writes and there is no
  login.** `reviewed_by` is an unverified claim, which is fine on a laptop
  and not fine on a public URL where anyone with the link could sign off
  escalations and override hard compliance flags. A read-only instance still
  renders the queue, its override warnings and its history — the design is
  what is worth showing — and refuses decisions. Off by default so local
  work is unaffected, and the write path is guarded as well as the widgets,
  not just disabled in the UI.
- **Requirements pinned exactly.** The committed artifacts are pickles;
  unpickling a scikit-learn or LightGBM estimator under a different version
  warns or fails, and an instance that loads a model under an untested
  library version is scoring with something nobody checked. A test asserts
  the pins stay exact rather than drifting back to `>=`.
- **Verified against the committed tree, not the working tree.** The staged
  tree was exported to a clean directory with no source data, and there:
  all six seals verify, all six audit chains verify, every page renders,
  the read-only notice appears, and one real case per vertical scores end to
  end. Testing this on a machine that still has the 2.7 GB would have proved
  nothing — every property here is one that only breaks in the environment
  nobody runs the suite in, which is why `tests/test_deployment.py` exists.
- Replaced `use_container_width`, whose removal date has passed, with
  `width="stretch"`.

## Phase 10 — two measurement bugs and a silently ignored parameter (2026-12-06)

Three defects that all have the same shape: a thing that looked like it was
working, was checkable, and had never been checked.

- **The demos were scoring their own training data.** Every
  `run_samples.py` drew its cases with `df.sample()` over the whole
  dataset, so roughly four in five were rows the model had been fitted on.
  The reported AUCs in `docs/*_model_report.md` were always computed on the
  proper test split — the *demo* was the leak, and the demo is what gets
  screenshotted and shown in a viva. Now one shared `tools/holdout.py`
  reproduces `train.py`'s split and all six demos draw from the held-out
  rows only, forced bad cases included: a forced row is still a scored row.
- **The split is recovered from the labels alone, which is sound and is
  proved rather than asserted.** scikit-learn's stratified shuffle derives
  the partition from `y`, `test_size` and `random_state` and never inspects
  `X`, so a 20-case demo need not pay for a 308k-row feature build.
  `tests/test_holdout.py` asserts, per vertical, that the cheap split
  returns exactly the indices the full `train_test_split(X, y, idx, ...)`
  call returns. Refactoring `threshold_study.py` onto the same helper
  regenerated its report **byte-identically**, which is the other half of
  the proof.
- **`holdout_split` checks itself against the sealed metadata.** The
  reproduced test-row count and seed must match what `metadata.json`
  recorded at training time, or it raises. Reproducing a split is only
  worth anything while nothing has drifted, and a silent mismatch would
  reintroduce precisely the leak the module exists to prevent.
- **The artifact seal covered a stale `metadata.json`.** Phase 7 put
  `write_manifest` *before* the metadata write in all six `train.py`
  files. Nothing caught it, because training is deterministic: the stale
  digest kept matching until a retrain genuinely changed the metrics, at
  which point a legitimate retrain looked like tampering and every model in
  that vertical refused to load. **A tripwire that only passes while
  nothing changes is not a tripwire.** Sealing now happens last, and
  `test_training_seals_after_writing_every_artifact` asserts the ordering in
  the source — `verify_directory` cannot catch this on its own, since disk
  state stays self-consistent right up to the moment it matters. The test
  was mutation-checked by reintroducing the bug.
- **KYC's `subsample=0.8` had never done anything.** LightGBM only bags
  every `subsample_freq` iterations and that defaults to 0, so the
  parameter was silently ignored for the model's whole history —
  predictions were bit-identical to omitting it. Enabling it with
  `subsample_freq=1` lifts calibrated **AUC 0.6700 → 0.7103**, KS 0.2967 →
  0.3186, Brier 0.1142 → 0.1123, and LightGBM now beats the XGBoost
  baseline by a wider margin (0.7103 vs 0.6658). Checked for seed luck
  before shipping: bagging wins on **5/5 independent splits and 5/5 model
  seeds**, mean gain +0.024 AUC. The headline +0.040 on the shipped split
  flatters it — seed 42 happened to sit at the low end of the no-bagging
  range — so +0.024 is the number to quote.
- **A better model *raised* KYC's review rate, and that is the correct
  outcome.** Held-out review rate went 14.1% → 20.8% while missed bads fell
  **67.4% → 53.2%**. Sharper separation moved cases out of "confidently
  good" and into the ambiguous middle where they belong, so the queue grew
  slightly and 14 points fewer genuinely risky applicants were waved
  through. This directly contradicts the intuition behind Phase 9's
  original request: a better model does not necessarily mean less human
  review — it means review spent on the right cases. Worth stating plainly
  because the opposite is the natural assumption.

## Phase 9 — how much human review is actually necessary (2026-12-06)

Started as "make the model good enough that the human check becomes very
low". Measuring it first turned the request into three separate questions,
one of which must not be answered the way it was asked.

- **The grey band was dead code, and the declared band was a lie.** The
  Manager required `confidence_band == "high"` before auto-deciding, and
  `confidence_band()` defines `high` as a score within 0.15 of 0 or 1. So
  the confidence gate was strictly *stronger* than the grey band it
  guarded: every score the band would have caught had already escalated
  for low confidence. `GREY_BAND_SCORE` was unreachable, and the
  `0.35/0.65` band four verticals declared in config had no effect — the
  real boundary was `0.20/0.80`, set by that hardcoded margin and
  documented nowhere. Fixed by splitting the two questions the gate had
  conflated: **coverage** ("can we vouch for this score at all",
  `escalate_on_confidence_bands: [unreliable_input]`) from **risk level**
  (the grey band). The configs now state the boundary the system has
  actually been enforcing all along.
- **The repair is behaviour-preserving, and that was verified rather than
  asserted.** Old and new `_decide` were run over 10,001 probabilities ×
  all six verticals. Exactly one point differs: at `p = 0.80` in the four
  0.20/0.80 verticals, `reject` becomes `escalate` — the safer direction,
  and only because `0.35 - 0.15 = 0.19999999999999998` in binary floating
  point, so the old upper edge sat a hair inside the band. Every other
  input decides identically.
- **The premise did not survive measurement.** `tools/review_load.py`
  classifies every escalation in the audit log by *who can change it*:
  **64% mandated** (RBI/IRDAI — `CL-CONSENT-001` alone is 17 of 33),
  **27% internal policy** (all of it `INS-HIGHVALUE-001`), **9% model**.
  So a better model can address at most 9% of the queue, and the largest
  block is not ours to reduce at any accuracy. The 27% was checked rather
  than assumed worth keeping: high-value claims run 8.73% fraud against a
  5.99% base rate (**1.46× lift**) and carry 20.5% of all fraud, so the
  rule earns its keep.
- **The thresholds are already too loose, not too tight.**
  `tools/threshold_study.py` scores each vertical's held-out split and
  reports what the current policy auto-approves with no human: **67.0% of
  loan defaulters, 67.4% of KYC risk cases, 91.9% of insurance fraud**.
  Loosening further to shrink the queue would trade a visible cost for an
  invisible one. This is recorded as a finding against the request, not a
  change — it is a risk-appetite decision for the team and the mentor.
- **The reduction that is available is triage, not elimination.** The
  queue is already ordered by score, and that ordering carries real signal
  *within* the escalated population: working only the first half of it
  reaches **98% of insurance fraud** and **97% of risky credit-limit
  accounts** (AUC 0.79 among high-value claims alone). credit_limit is the
  sharpest case — RBI forbids skipping any of those reviews, but the top
  25% of that queue holds 82% of the risk, so a mandated review can be
  *sequenced* even when it cannot be waived. That cuts human effort
  without touching a single compliance rule, which is the only honest
  lever when a regulator sets most of the workload.
- **Both reports are committed.** `docs/threshold_study_report.md` and
  `docs/review_load_report.md` are regenerable, and the viva answer to
  "why is 38% of your queue escalating?" is now a measurement rather than
  a guess.

## Phase 8 — the reviewer queue (2026-12-06)

Closes the largest gap in the project, and the one Phase 7 made glaring:
every control ends in "escalate to a human", and until now that human did
not exist. The decision was logged and the case stopped.

- **The queue is derived from the audit log, never stored.** No queue
  table, no status column, no state file — `pending()` recomputes from the
  log on every call. A stored queue is a second source of truth about what
  happened to a case, and a crash between "record the review" and "update
  the queue" would leave them disagreeing, at which point the audit log is
  no longer authoritative. Deriving it makes that class of bug
  unrepresentable. Cost, stated honestly: O(entries) per call rather than
  O(1), which at this scale is microseconds.
- **A review is appended, not applied.** The Manager's decision stays in
  the log untouched; the review is a new hash-chained entry beside it.
  Required for an append-only log, and it preserves a fact mutation would
  destroy — "the model escalated and a human approved" is the signal that
  a threshold is wrong or a rule is misfiring.
- **Re-scoring re-opens a case.** Case ids come from the source data, so
  re-running a sample re-logs the same id. A review therefore applies to
  the Manager decision it *followed*, not to the case id in general: a
  sign-off on last week's evidence is not a sign-off on a fresh decision
  resting on a different model version or different inputs.
- **`AgentName.REVIEWER` rather than a new `actor` field.** A human is not
  an agent, but that enum is really the actor slot of an audit entry, and a
  new field would have meant a second schema version bump and another
  hash-compatibility migration for no gain in meaning.
- **Hard-flag overrides are recorded, not blocked.** Clearing a false
  positive is what escalation is for, and a block would be worked around
  outside the audit trail — strictly worse. Overrides are captured as an
  explicit list read from the log (never from the caller, so they cannot be
  hidden), held to 40 characters of justification rather than 15, and
  surfaced prominently. `overridable: false` on `RuleDef` would be a
  reasonable extension and is deliberately not assumed.
- **A review with no stated reason is not a review.** Rationale and
  reviewer name are both required, with whitespace normalised so spaces
  cannot pad out the minimum.
- **`record()` raises plain `ValueError` with readable text.** A raw
  pydantic `ValidationError` buries the reason under a type name, a
  location tuple and a docs URL — unusable in a UI, and the reason is the
  part the reviewer needs to read.
- **New Reviewer Queue page**, the only page in the app that writes
  anything. Filters for hard flags and untrusted input, risk-first ordering
  with an oldest-first alternative (risk-first can starve low-scoring cases
  indefinitely — offered rather than assumed away), full case detail read
  back out of the log, and a history of recorded reviews with overrides
  called out.
- **Known limit, stated in the UI as well as the docs:** `reviewed_by` is
  free text, so it is an attestation rather than an authenticated identity.
  Maker–checker separation needs authentication and is not implemented.
- 26 new tests (199 total), including one that fails if a page module is
  ever added without being registered in the navigation.

## Phase 7 — security hardening (2026-12-06)

Prompted by the midterm panel asking how we know an external attack cannot
weaken the models. Investigating before building changed the answer: the
most severe exposure had nothing to do with model accuracy. Full write-up in
`worksync/docs/security_model.md`.

- **18 unverified `joblib.load` calls were the worst finding.** joblib uses
  pickle, and unpickling executes code — a `.joblib` file is a program
  wearing a data extension. Anyone able to write to `model/artifacts/` had
  code execution, not merely a degraded model. New `core/integrity.py` seals
  each vertical's artifacts with a SHA-256 manifest verified *before*
  anything is unpickled.
- **The manifest's location is the design, not the hashing.** Digests sit at
  `model/artifacts.sha256`, outside the gitignored artifact directory and
  therefore tracked in git. Tampering with an artifact fails the check;
  tampering with the manifest to match shows up as a reviewable diff. Stated
  honestly: content integrity is not authentication, and someone with commit
  access defeats it.
- **Audit entries bound only version *strings*.** Editing `rules.yaml`
  without bumping its `version` left the log truthfully recording a lie.
  Schema 1.1.0 adds `ruleset_digest` (sha256 of the file's raw bytes) and
  `model_digest` (sha256 of the artifact manifest).
- **A hash chain commits to a serialization, so adding a field is a breaking
  change.** All 1,083 existing audit entries would have failed verification.
  `_hash_entry` is now version-aware — hash the fields that existed when the
  entry was written. Logs now hold mixed 1.0.0/1.1.0 chains that verify
  across the join.
- **Inputs were type-checked, never sanity-checked.** `income_total = 1e20`
  was a valid case, and trees do not extrapolate — they report a leaf as if
  they had seen a thousand such applicants. New `core/input_guard.py` gates
  on bounds fitted from each model's own training data.
- **`OneHotEncoder(handle_unknown="ignore")` was failing silently.** An
  unseen category became an all-zeros row — "no information" — with no
  error, warning or log entry. The guard checks the encoder's own fitted
  `categories_`, so it cannot drift out of step with the model.
- **The guard needed no change to the Manager.** It sets the confidence band
  to `unreliable_input`, which no vertical lists in `high_confidence_bands`,
  so the existing "not high confidence escalates" rule routes the case to a
  human. Reusing a reviewed decision path beat adding an unreviewed branch
  to the one component whose precedence order is deliberately fixed in code.
- **Two bugs found by measuring rather than by reading.** Percentile gating
  flagged `deductible = 300`, the observed *minimum* of the insurance data —
  so the gate now takes its boundary from the observed range and only its
  scale from percentiles. Then `value is None` missed pandas' float `nan`,
  making every missing bureau record look like an injected non-finite value:
  **48.6% false positives on the loan vertical's own training data.** After
  the fix, 1 in 12,000 (0.01%), with all four attack classes still caught.
  A safety control whose false-positive rate is unmeasured is not known to
  be a safety control.
- **Measured gaming resistance instead of asserting it**
  (`worksync/docs/gaming_sensitivity_report.md`). Attacks are clamped to the
  training maximum so the input guard cannot fire — a liar stays plausible,
  which is what distinguishes them from a vandal — and applied to the *raw*
  row so engineered ratios recompute as they would for a real applicant.
  Over 1,500 applications (117 not auto-approved): best achievable lie flips
  **25.6%** (claimed car ownership); the attested `EXT_SOURCE_2` carries
  **47.0%**, about **1.8x** the leverage. The claim is about the feature set,
  not model accuracy. Not a clean bill of health: 25.6% from one plausible
  lie is substantial, and attesting car ownership and education would help
  more than any model change.
- **Upload limits** (8 MiB / 1,000 rows / 500 columns). Size is checked
  before parsing, since `pd.read_csv` materialises the file; over-size is
  rejected rather than truncated, because scoring 1,000 rows of a 10,000-row
  file and reporting success would mean the operator believes cases were
  decided that never were.
- **Documented what is still undefended**, including the one that undercuts
  the rest: the hash chain has no external anchor, so an attacker who
  rewrites the *whole* log can recompute every hash and pass
  `verify_chain()`. Chaining detects partial edits, not wholesale
  replacement.
- 53 new tests (174 total).

## Phase 6 — verticals 5 and 6, and the extensibility experiment (2026-12-06)

- **Prediction committed before implementation** (`ed298a8`), so the
  timestamp shows it preceded the work: ~1,870 LOC, ~3h35m, and exactly 2
  lines of `core/`. Full write-up in `docs/extensibility_experiment.md`.
- **Collections / early warning (vertical 5).** 172,225 customers
  aggregated from `POS_CASH_balance.csv` (10.0M rows) and
  `installments_payments.csv` (13.6M rows) — files every previous write-up
  listed as an unused limitation. Strict temporal split: features from
  months -12..-7, label from -6..-1. Cohort excludes customers already 30+
  DPD, because early warning means predicting new deterioration rather
  than re-identifying known delinquents. Label is RBI's SMA-0 bucket, a
  regulatory category rather than an invented proxy. Calibrated AUC 0.7543.
- **Credit limit increase (vertical 6).** 93,872 cardholders from
  `credit_card_balance.csv` (3.8M rows), same two-window design.
  Calibrated AUC 0.8665, second only to BNPL across the six.
- **A regulation shaped the architecture, not just a threshold.** RBI
  Credit Card Directions 2022 para 11(b) forbids unilaterally raising a
  limit, so `CL-CONSENT-001` is unconditional and 100% of credit-limit
  cases escalate. The score still ranks the reviewer's queue; a test
  asserts it is not near-constant, since a model that can neither decide
  nor rank would be decorative.

### What the experiment found

- **`core/` prediction was exact: 2 lines, both enum members.** No agent,
  the orchestrator, the rule engine or the audit log changed. But the
  wording of the central claim is now corrected throughout the docs —
  `Vertical` is a *closed* enum, so the honest claim is "no structural
  change to the core", not "no change".
- **Code volume was 24% over** (2,319 actual vs 1,870 predicted), almost
  all of it in the time-series aggregation scripts, which needed more care
  than the loan vertical's bureau join suggested.
- **Threshold defaults do not transfer across base rates.** Both new
  verticals have ~2% base rates, so a calibrated model puts nearly all its
  mass below 0.1 — only 0.96% of collections cases score above the
  inherited 0.35 grey-band floor. The shared band would auto-decide 99% of
  cases and discard the model entirely. Fixed in config, but it means the
  project's shorthand for adding a vertical ("retrain a model, author a
  rule set") understates the work: thresholds must be re-derived too.
- **Shared source data broke the upload detector.** Verticals 1-4 came from
  four unrelated datasets, so their column schemas happened to be disjoint
  and nothing had ever tested that assumption. Collections shares eight
  application-level columns with loan, which made a clean loan file report
  "ambiguous" — a direct regression of the decisive-declaration behaviour
  added in `fe21d4d`. Detection now weights columns by whether they are
  distinctive to one vertical; shared columns still count towards data
  completeness but not towards identity.
- **The predicted strain was real but cheap.** Neither new vertical has a
  sensible automated adverse action. `grey_band_upper: 1.0` makes the
  auto-reject branch unreachable — config, not a change to
  `DecisionOutcome`. Both verticals have a test asserting no case returns
  "reject".
- **The reported time (31 min vs 3h35m predicted) is the weakest number
  here** and is labelled as such: one agent, working continuously, with
  four finished verticals as templates. The LOC figures transfer; the time
  figure does not. What it does show legitimately is the relative cost of
  the second vertical against the first (8 min vs 23).

121 tests pass.

## Post-Phase-5 — rule citations checked against the source (2026-10-06)

- **Every rule now declares a `basis`: `regulation` or `internal_policy`.**
  Previously all 17 rules were `verified: false` with only general-guidance
  citations, so the Rule Sets page showed "not verified" on everything —
  including rules that never claimed to come from a regulation. The two
  cases are different: a regulation citation can be checked; a business
  threshold (DTI 0.6, age 21, BNPL amount 10,000) has nothing to check.
- **Regulation citations were checked against the official text, not
  recalled.** Each section number was copied from the regulator's own page
  or PDF, and the rule carries `reference_url` and `verified_on`:
  - RBI (Digital Lending) Directions, 2025, para 7(i) — creditworthiness /
    economic profile (LOAN-KYC-001).
  - RBI KYC Master Direction, 2016 (updated 14 Aug 2025): Section 16 (CDD
    documents — LOAN-DOC-001, KYC-DOC-001), Sections 10 and 51(a) (sanctions
    lists — KYC-SANCTIONS-001), Section 41 (PEPs — KYC-PEP-001).
  - IRDAI (Insurance Fraud Monitoring Framework) Guidelines, 2025
    (IRDAI/IID/GDL/MISC/112/10/2025), para 5.4.1 — insurers must define Red
    Flag Indicators; four insurance rules are our RFIs under it.
- **Where no regulation prescribes the rule, it says so.** DTI, age, leverage,
  adverse media, velocity, both BNPL amount rules and the insurance
  high-value rule are now `internal_policy`. Where a related regulation
  exists, it is linked as context, not claimed as the source.
- **The schema enforces this:** `RuleDef` rejects `verified: true` without a
  URL and date, and rejects `verified: true` on an internal-policy rule.
  "Checked" means checked against the text on that date, not legal sign-off:
  regulations change, so the date and link are there to re-check.
- **Rule Sets page:** each rule is now one card, with its condition inside it
  as a readable expression (`annuity_income_ratio > 0.6`, `AND`/`OR`/`is
  missing`) instead of a separate raw-JSON expander underneath.

## Post-Phase-5 — decisive vertical declaration (2026-10-06)

- **Split "which vertical is this?" from "how complete is the data?"**
  Detection previously used one number — coverage (matched columns ÷ the
  vertical's full schema) — for both. A file with 8 loan columns and zero
  columns from any other vertical scored 32% and was shown as a "possible
  match," even though it is unambiguously a loan file; it's just
  incomplete. New `classify_upload()` declares a vertical when the evidence
  is decisive (≥3 matched columns, and the runner-up matches ≤25% as many),
  and reports thin data as a separate "incomplete data" warning.
- Verticals are now ranked by number of matched columns (evidence) rather
  than coverage, which favoured verticals with smaller schemas.
- "Ambiguous" is now reserved for genuinely unclear files: fewer than 3
  recognizable columns, or two verticals both matching substantially. A test
  pins this: `["Age", "Sex", "Time", "Amount"]` (two insurance columns, two
  BNPL columns) must stay ambiguous rather than be forced into a vertical.
- Added `worksync/samples/blind/`: six neutrally-named test files with messy
  headers built from real rows (labels removed), plus an answer key. All six
  are now classified correctly — including the partial loan file (declared,
  flagged incomplete) and an unrelated HR file (not a vertical).

93 tests passing.

## Post-Phase-5 — robust upload detection + real accuracy gains (2026-10-06)

Prompted by: "I want the accuracy to be better... and if a random csv file
is uploaded it should be declared which vertical it belongs to... dead
accurate." Scoped down first (see conversation): image/JPEG upload support
was explicitly deferred — no vertical model consumes images, there's no
labeled image dataset anywhere in this project, and the original brief
scoped document/image handling as metadata-only. Everything below is CSV/
JSON detection robustness and real, measured model-accuracy improvements.

- **Detection is no longer brittle to column-name casing/spacing.**
  `detect_vertical()` previously required exact-case header matches — a
  genuinely "random" file almost never has those. Added `_normalize_col()`
  (case/whitespace/separator-insensitive) and a fuzzy-matching fallback
  (`difflib.SequenceMatcher`, threshold 0.88) for near-misses like typos or
  minor abbreviations in `_match_columns()`. Guarded with a dedicated test
  (`test_no_vertical_fuzzy_matches_another_verticals_raw_columns`) that
  checks every vertical's own raw columns score zero coverage against every
  *other* vertical — fuzzy matching must never create cross-vertical false
  positives.
- **Fixed a real correctness gap this surfaced: detecting the vertical
  correctly doesn't mean the pipeline actually reads the file correctly.**
  Every adapter does exact-case lookups (`row.get("AMT_INCOME_TOTAL")`), so
  a file with slightly different headers would get the *right vertical
  label* but *every feature would silently come back None* — a techni­cally
  "declared" vertical producing a meaningless decision. Added
  `canonicalize_uploaded_columns()`, which renames the uploaded DataFrame's
  columns to the vertical's canonical names using the same matching logic
  as detection, applied in Case Submission before the row ever reaches
  `row_to_case()`. Verified end to end with a real messy-header loan CSV
  (lowercase, spaces instead of underscores) in the running app: correctly
  declared "Loan Approval," correctly populated `AMT_INCOME_TOTAL` /
  `AMT_CREDIT` / etc. from the actual uploaded values, and produced a real
  decision — not just a correct label.
- **Case Submission's upload flow now auto-switches to a high-confidence
  detected vertical (≥60% coverage)** instead of requiring a manual confirm
  click — "declare" means declare, not "suggest and wait." Moderate
  confidence (30–60%) still asks for confirmation; below 30% it says so
  plainly and asks the user to pick manually rather than guessing.
- **Loan model: joined `bureau.csv`** (Home Credit's own credit-bureau
  history data, 1.7M rows / ~306k applicants) — the single highest-value
  known feature addition for this dataset, previously flagged as "a natural
  extension" in the Phase 3 changelog entry and now built. New
  `model/build_bureau_features.py` aggregates it once per SK_ID_CURR
  (count/active/overdue loan counts, credit sums, max overdue) into
  `data/processed/loan_bureau_features.csv` (gitignored, regenerate via
  `python -m worksync.verticals.loan.model.build_bureau_features`);
  `adapter.py` looks up by SK_ID_CURR with a process-cached loader,
  degrading to `None` for any case with no bureau history (every uploaded/
  new case, since there's no live bureau API here — same honest missing-
  data handling as any other field). **Real result: calibrated AUC 0.7562
  → 0.7616, KS 0.3885 → 0.3953.** Modest, genuine, not fabricated.
- **KYC/AML model: regularized hyperparameter retune** (num_leaves 15→31,
  added `min_child_samples`/`subsample`/`colsample_bytree` for a dataset
  this small, fewer estimators to compensate). **Real result: calibrated
  AUC 0.6584 → 0.6700, KS 0.2470 → 0.2967.**
- **Insurance: tried the same style of retune, it made AUC slightly worse
  (0.7909 → 0.7882) — reverted.** Reported here rather than silently
  discarded, because "we tried X and it didn't help" is itself real
  information, and this project's standard throughout has been to report
  real numbers, not just the ones that look good.
- **BNPL: left untouched.** Already the strongest model (AUC 0.9357) on
  the largest, cleanest real dataset; no evidence more tuning would help
  enough to justify the risk, and insurance's regression was a caution
  against tuning for its own sake.
- No ceiling-breaking claims: an upload can now be *read* correctly and a
  vertical can be *declared* with real confidence scoring shown, not
  guessed in a black box — but "dead accurate" isn't a real bar for any
  fraud/credit model, and these AUCs (0.67–0.94 depending on vertical) are
  reported as exactly what they are.

88 tests passing (5 new: detection case/spacing-insensitivity, fuzzy-match
tolerance, the cross-vertical false-positive guard, canonicalization, and
an end-to-end messy-upload-to-real-decision test).

## Post-Phase-5 — polish pass (2026-10-06)

Small, low-risk refinements after the enterprise redesign, prompted by
"any minute changes that can improve it":

- **`[client] toolbarMode = "viewer"`** in `.streamlit/config.toml` hides
  Streamlit's own "Deploy" button and hamburger menu — those read as dev
  tooling, not part of a shipped product.
- Added a browser-tab favicon (`page_icon="◆"`) — previously blank.
- **Breadcrumb-style page headers** (`Governance / Audit Explorer` instead
  of just `Governance`) across all five non-Overview pages.
- Fixed one inconsistent empty state in Case Submission (`st.caption`
  instead of the `.ws-panel` card style every other empty state uses).
- **Timestamps in data tables now render as `2026-10-06 03:41:16`**
  instead of raw ISO-with-offset — applied in the shared audit-trail table
  component and the Audit Explorer's case list (sorting still uses the
  underlying `datetime`, only the displayed string changed).
- Thousands separators on KPI counts (Overview, Audit Explorer) —
  cosmetic now, matters once case volume grows past 1,000.
- Fixed a 0.5px layout jiggle on the Case Submission vertical cards: the
  selected card's border was 1.5px vs. 1px unselected, shifting content by
  half a pixel on click. Both now render at a constant 1.5px, color-only
  change on selection.

No logic changes — 83 tests still pass.

## Post-Phase-5 — enterprise BFSI console redesign (2026-10-06)

- **Restructured the single-page Streamlit app into a multi-page console**
  (`st.navigation`, Streamlit 1.65) with the sections a BFSI decisioning
  platform's SRS actually asks for: Overview, Cases → Case Submission,
  Governance → Audit Explorer / Rule Sets / Models & Bands, System → Agent
  Health. The brief for this also described a Reviewer Queue and Human
  Review workspace with persistent assignment, priority and override
  history, and a System Health page for a separate API Gateway/Orchestrator/
  database — **none of those exist in this project** (no REST API, no
  database, no user accounts), so rather than fabricate placeholder data
  for them, they were left out and flagged to the user. Every page that
  *was* built uses only real, already-existing data sources: the persisted
  hash-chained audit log, the actual `rules.yaml` per vertical, and the
  real `model/artifacts/metadata.json` written by each vertical's own
  `train.py`.
- **`worksync/app/pipeline.py`**: all vertical/orchestrator/upload-parsing
  logic, extracted out of the single app file so every page can share it
  without duplication. `worksync/app/design.py`: the enterprise dark theme
  (near-black navy background, two panel shades, a single restrained accent
  blue, semantic colors used only for state) plus reusable components (KPI
  rows, badges, the pipeline diagram). `worksync/app/components.py`: the
  shared result-rendering blocks (decision banner, risk/compliance/why/
  timeline/audit) used identically by Case Submission (a case just run) and
  Audit Explorer (a case reconstructed from the log) — one implementation,
  not two that could drift.
- **New: `reconstruct_case_result()`** rebuilds a full `CaseResult` (risk +
  compliance + decision) for *any* previously logged case by reading only
  the persisted JSONL audit entries and re-validating their payloads back
  into the real pydantic models — this is what lets the Audit Explorer show
  complete historical case detail even after an app restart, not just the
  current session's last-run case. It is a read path only; it does not
  re-run the agents (that's what `replay()` already does).
- **New: `summarize_audit_log()`** computes genuine KPIs (total cases,
  outcome counts, average risk probability, average analyst→manager
  processing time, chain-verification status) directly from each
  vertical's audit log. The Overview page shows these, or an explicit
  "no cases run yet" state — never placeholder numbers.
- **Theme via `.streamlit/config.toml`**, not CSS overrides fighting
  Streamlit's defaults — `primaryColor` etc. set there so native widgets
  (buttons, the active-tab underline, radio selection) pick up the accent
  blue automatically instead of Streamlit's default red.
- **Found and fixed the same HTML-block-termination bug a second time, in
  a new place**: the pipeline diagram's inline SVG (a single `st.markdown`
  call, not a concatenation this time) rendered only its top half — the
  Manager/decision/Audit portion leaked out as literal visible text. Cause:
  Streamlit's CommonMark-based renderer treats `<svg>` as a generic block
  tag (not a `<style>`/`<script>`/`<pre>` "verbatim until closing tag"
  element), so a *single blank line inside the SVG* (used purely for
  visual grouping in the source) terminated the HTML block early. Fixed by
  rewriting the diagram as one unbroken string with zero internal blank
  lines, matching the lesson from the stat-card bug. Audited every other
  multi-line HTML block in the new pages for the same risk — all clear.
  This is the second time this exact class of bug has appeared and the
  second time it was only caught by actually loading the page in a
  browser, not by linting, type-checking, or the test suite.
- `worksync/tests/test_streamlit_app.py` updated to import from
  `worksync.app.pipeline` (where the logic now lives) instead of
  `worksync.app.streamlit_app`. All 83 tests still pass unchanged
  otherwise — this was a presentation-layer restructure, not a change to
  any agent, model, rule, or decision logic.

## Post-Phase-5 — tactile visual pass on the demo app (2026-10-06)

- **Custom stat-card component (`stat_card_row()`) replaces `st.metric`**
  for risk probability / confidence / flag count — bordered tiles with a
  colored top accent, shadow, and hover lift, consistent with the card
  language used everywhere else (compliance flags, landing page).
- **Hover/press states added throughout**: cards lift on hover (translateY
  + shadow), buttons lift on hover and depress on click (scale .98,
  darker shadow), the file-upload dropzone highlights on hover, tabs get
  a background tint on hover and an animated underline transition.
  "Tactile" specifically meant interactive elements should visibly respond
  to being touched, not just exist — this is the direct fix for that.
- **Animated topbar and fade-up entrance** on cards/stats/decision banner
  (`wsyncFadeUp` keyframe) — new content appearing (after clicking Run)
  now visibly settles in instead of popping in static.
- **Found and fixed a real rendering bug while building this**: concatenating
  multiple multi-line, Python-source-indented HTML f-strings for the stat
  cards produced a blank-looking line between cards. Streamlit's markdown
  renderer (CommonMark semantics) treats a recognized `<div>`-starting
  block as raw HTML only until the next blank line — after that, a line
  indented 4+ spaces reverts to being parsed as a Markdown code block.
  The second and third stat cards were rendering as literal `<div...>`
  text in the browser, not broken Python — only visible by actually
  loading the page, not from a lint or test. Fixed by building each card
  as a single line with no internal newlines/indentation; documented in
  `stat_card_row()`'s docstring so the next multi-card HTML helper doesn't
  reintroduce it.
- All colors/spacing centralized into CSS custom properties (`--wsync-*`)
  at the top of `inject_css()` instead of scattered hex literals, so the
  palette can be adjusted in one place.

## Post-Phase-5 — explicit landing page instead of auto-running on load (2026-10-06)

- **The app no longer runs a case the instant it loads.** Previously it
  auto-ran row 0 of the Loan sample dataset on first paint, which read as
  a bug/unfinished state rather than a deliberate default — a fresh visit
  showed "real" results from data nobody asked to see yet. Now the
  pipeline only runs when the user clicks **"Run this case"** in the
  sidebar; before that, a landing screen explains what the app does and
  summarizes the four verticals.
- **Implementation: `st.session_state["active_case"]` holds the last case
  that was explicitly submitted** (vertical key, row, row index) — set
  only inside the `if run_clicked:` branch. The sidebar's vertical/row/
  upload selection is always live, but it doesn't re-run the pipeline on
  every tweak; the displayed result stays pinned to whatever was last
  explicitly run until Run is clicked again. This is a standard "configure
  then submit" pattern, not a core/ or adapter change — nothing about the
  four-agent pipeline changed, only when the demo app chooses to call it.
- `render_landing()` reuses the existing `.wsync-card` styling so it reads
  as part of the same design system, not a bolted-on splash screen.

## Post-Phase-5 — automatic vertical detection on upload (2026-10-06)

- **Upload no longer requires picking the vertical first.** "Case source:
  Upload a file" now shows a single file picker; `detect_vertical()`
  compares the uploaded file's column headers against each vertical's
  `RAW_COLUMNS` (added to the three adapters that didn't already have one —
  `loan/adapter.py` already did) and scores each vertical by what fraction
  of its expected schema is present. The detected vertical pre-selects a
  normal override dropdown — never a silent, unconfirmable auto-route —
  and a "column match scores" expander shows the scoring for all four so
  the choice isn't a black box.
- **This is a column-signature match, not a model.** No training, no
  embeddings — exact header names are what every adapter already keys off
  (`row.get("AMT_INCOME_TOTAL")` etc.), so a header match is a faithful
  proxy for "will this adapter actually populate its features from this
  file," and it's fully explainable (the match-score table *is* the
  reasoning). Verified against all four `worksync/samples/*` files: 100%
  coverage for BNPL/insurance, 92-96% for KYC-AML/loan (a couple of
  optional columns missing from the samples), 0% cross-contamination
  between verticals.
- **Low-confidence matches (<40% coverage) surface a warning instead of
  silently picking the top score** — important because an upload with very
  few matching columns is exactly the case where guessing wrong is most
  likely and most costly (wrong rules, wrong model, wrong decision).
- **No `core/` changes** — detection lives entirely in `app/streamlit_app.py`
  and reads each vertical's own `RAW_COLUMNS`; the four-agent pipeline
  underneath is identical whether the vertical was picked manually or
  detected.
- Template downloads moved into a "Need a template first?" expander
  listing all four verticals, since the vertical isn't known before upload
  anymore.
- `worksync/tests/test_streamlit_app.py`: one detection test per sample
  file (must match its own vertical, zero coverage elsewhere) plus an
  unrelated-columns case that must return zero confidence everywhere.

## Post-Phase-5 — professional redesign of the demo app (2026-10-06)

- **Rebuilt the app around a decision, not a data dump.** Previous layout
  led with raw tables (case record, then risk metrics, then decision
  buried below). Now: a live processing stepper, then a prominent color-
  coded decision card with a plain-English conclusion up front, then
  supporting detail in tabs (Risk analysis / Case record / Compliance /
  Audit trail) — the verdict is the first thing anyone sees.
- **`Orchestrator.run_case_with_detail()` gained an optional `on_step`
  callback** (`core/orchestrator.py`), called after each of the four
  pipeline stages. Additive and backward compatible — every existing
  caller that doesn't pass it behaves identically. This lets the demo show
  genuine per-stage progress (ingest → analyst → compliance → manager)
  instead of faking it with a generic spinner; the UI never pretends a
  step finished before the underlying agent call actually returned.
- **`build_narrative()` composes a 2-4 sentence plain-English explanation**
  of the decision from the actual `Decision`/`ComplianceFlags`/`RiskOutput`
  objects — which hard rule fired (if any) and why, the dominant SHAP
  signal and its direction, and a count of any additional soft-flag notes.
  Not a canned string per outcome type — it reads differently case to case
  based on what actually happened.
- **A risk gauge renders where the score sits relative to the vertical's
  own grey-band config** (`orchestrator.manager.config.grey_band_lower/
  upper`), color-zoned green/amber/red, so "why didn't this auto-decide"
  is visible at a glance instead of requiring someone to read the
  Manager's threshold config.
- **Compliance flags render as individual cards** (severity-colored left
  border, action/severity chips, citation + verified status) instead of a
  raw dataframe — easier to scan when there are several flags on one case.
- Fixed a singular/plural grammar bug in the narrative ("1 additional note
  were recorded" → "was recorded"), caught by actually reading the
  rendered output in the browser, not by a test.
- `worksync/tests/test_parity.py`'s source scan now skips `._*` files —
  unrelated to the redesign, but hit while testing on this filesystem
  (macOS AppleDouble sidecar files from a cross-volume copy were being
  picked up by the `*.py` glob and crashing the UTF-8 read).

## Post-Phase-5 — file upload in the demo app (2026-10-05)

- **`app/streamlit_app.py` gained a "Case source" toggle: sample dataset
  (existing) vs. upload a file.** Upload accepts CSV (one or more raw rows)
  or JSON (one record, or a list of records), in the vertical's own raw
  column format — the same columns its Kaggle/synthetic source file uses,
  not the engineered `CaseRecord` feature names. A per-vertical template
  download button (generated from the sample dataset's first row, ground-
  truth column stripped) tells the user exactly which columns to fill in.
- **`_ensure_id()` fills in a synthetic entity id** (`upload-{n}`) when an
  uploaded row is missing the raw id column that vertical's `row_to_case`
  reads (`SK_ID_CURR` for loan, `applicant_id` for KYC/AML) — an uploaded
  case won't have Kaggle's internal id, and without this it would read as
  `loan-None`. Works identically for a pandas row or a parsed JSON dict,
  since both support `.get`/`.copy()`/item assignment.
- **No `core/` or adapter changes were needed** — an uploaded row runs
  through `spec.row_to_case()` and `orchestrator.run_case_with_detail()`
  exactly like a sample-dataset row, because the adapters already treat
  missing/null raw fields gracefully (built in Phase 3, not new). This is
  more evidence for the parity claim: the demo's input path changed, the
  four-agent pipeline underneath did not.
- **`worksync/tests/test_streamlit_app.py`**: parsing/id-filling unit
  tests (always run) plus one full-pipeline test per vertical that has
  artifacts present — including a sanctions-match KYC/AML upload that must
  hard-reject, proving the uploaded path enforces compliance rules exactly
  like the sample-dataset path does.

## Phase 1 — Lock the contract (2026-09-24)

- **Repo layout** follows the brief exactly: `core/` is vertical-agnostic,
  `verticals/<name>/` holds everything vertical-specific. Enforced later by
  `tests/test_parity.py` in Phase 5 (no `if vertical ==` in `core/`).
- **Schemas are pydantic v2 models, JSON Schema is exported from them**
  (`core/schemas/export_json_schema.py`), not hand-written — keeps the two
  representations from drifting apart. `schema_version` is a plain string
  (`"1.0.0"`) on every contract object so future breaking changes are
  detectable at replay time.
- **`CaseRecord.features` is an untyped `dict[str, Any]`.** This is the one
  place vertical-specific data lives inside an otherwise-fixed schema. The
  alternative (a typed field per vertical) would have forced schema changes
  per vertical, which breaks the project's core claim. Tradeoff: no
  pydantic-level validation of feature contents — validation for
  vertical-specific features happens in that vertical's adapter, not in
  `core/`.
- **`ComplianceFlags` carries a `ruleset_version` and each `ComplianceFlag`
  carries `verified: bool`, defaulting to `False`.** Per the brief, every
  AI-authored regulatory rule starts unverified until a team member checks
  it against the current Master Directions — this is enforced at the schema
  level so an unverified rule can't silently look authoritative in a report.
- **`BaseAgent.handle(Envelope) -> Envelope`** is the only interface. Agents
  never call each other directly — the orchestrator (Phase 2) is the sole
  router. This is what makes the Phase 5 structural-parity test meaningful:
  if agents called each other directly, "the same agents ran every
  vertical" would be harder to prove mechanically.
- **Manager authority model: bounded authority, per `docs/manager_authority.md`.**
  Chosen as the default (not yet confirmed with mentor) because it is the
  easiest position to defend in a regulated setting and keeps all
  vertical-specific tuning in config rather than in `Manager` code.
  **Open item:** needs mentor (Dr. Azra Nazir) sign-off before Phase 2.

## Phase 2 — Shared core (2026-09-24)

- **Rule conditions are a small closed YAML DSL, not `eval()`.** Leaf
  comparisons (`field`/`op`/`value`) plus `all`/`any`/`not` combinators cover
  every rule shape we need for RBI/IRDAI-style checks without letting a rule
  file execute arbitrary Python. Rejected: `eval()`/`simpleeval` on a string
  expression — faster to write but an unnecessary injection surface for a
  file that (per the brief) starts as AI-authored and `verified: false`.
- **Manager Agent precedence is fixed in code; only thresholds are config.**
  `manager.py` hard-codes the four-step order from
  `docs/manager_authority.md` (hard flag > confidence gate > grey band >
  default escalate). `ManagerConfig` (loaded from each vertical's
  `manager_config.yaml`) only supplies the grey-band bounds, which
  confidence labels count as "high," and whether a soft flag alone forces
  escalation. This is what makes "the Manager needs no structural changes
  across verticals" checkable, not just claimed.
- **Audit Agent logs one entry per agent observation (Analyst, Compliance,
  Manager), not one entry per case**, despite the brief's "one immutable,
  replayable log entry per case" phrasing. Reasoning: the same brief also
  says the Audit Agent "observes every agent's input, output and timestamp"
  for all three of D/E/F in the flowchart, and a single entry can't be
  hash-chained against a single well-defined predecessor if it's written
  before all three agents have run. Chaining per-observation still yields
  one append-only, tamper-evident, replayable *trace* per case (see
  `AuditLog.entries_for_case` / `.replay()`), which is what the checkpoint
  ("audit-log tampering is detected") actually tests. Flagging this as an
  interpretation, not a silent one — happy to switch to a single
  end-of-case entry if that's what was meant.
- **`AuditLog.replay(case_id, analyst, compliance, manager)` takes live agent
  instances rather than being a free function in `core/`.** Replay has to
  actually re-run a vertical's real model and rules to prove reproducibility,
  and `core/` cannot import anything vertical-specific — so the caller
  (tests here, the CLI/app later) supplies the already-configured agents for
  that vertical's replay.
- **The Phase 2 "dummy vertical" fixture lives under
  `tests/fixtures/dummy_vertical/`, not `verticals/dummy/`.** `verticals/`
  is reserved for the four real BFSI verticals per the repo layout in the
  brief; a fifth non-BFSI directory there would need its own explaining in
  the Phase 5 parity report for no reason. The dummy stub model, rules and
  manager config exist solely to exercise the pipeline in tests.
- **Hash chain: `entry_hash = sha256(entry_json_without_entry_hash +
  prev_hash)`**, genesis `prev_hash` is 64 zero characters. Verified in
  `test_audit_agent.py` that both tampering with an old entry's payload and
  deleting an entry are detected (chain breaks at the first bad index).

## Phase 3 — Loan reference vertical (2026-09-24)

- **`adapter.engineer_features()` is the single source of truth for feature
  engineering**, called by both `adapter.row_to_case()` (inference) and
  `model/train.py` (training matrix), to rule out train/serve skew by
  construction rather than by convention.
- **Feature set is a curated ~25-feature subset of the raw 122 Home Credit
  columns** plus standard ratios (credit-to-income, annuity-to-income,
  goods-to-credit, mean of the three `EXT_SOURCE_*` bureau-style scores) and
  age/tenure in years. No joins against `bureau.csv`,
  `previous_application.csv`, etc. — per the brief's "keep feature
  engineering simple" instruction. `DAYS_EMPLOYED`'s known 365243 sentinel
  (Home Credit's own placeholder for "not currently employed") is mapped to
  `None`, not treated as a real value.
- **Calibration: `CalibratedClassifierCV(FrozenEstimator(lgbm), method=
  "isotonic")` fit on a held-out slice of the training split (not the test
  split).** The brief's originally-planned `cv="prefit"` API was removed in
  scikit-learn ≥1.6 (installed: 1.9.1) — `FrozenEstimator` is its
  replacement. Bumped `requirements.txt` to `scikit-learn>=1.6` accordingly.
  This is a dependency-API accommodation, not a scope change.
- **XGBoost is trained and reported on, never used for scoring** — matches
  the brief's "LightGBM as primary, XGBoost as comparison baseline."
- **SHAP explains the base (uncalibrated) LightGBM model**, not the
  calibrated wrapper — `shap.TreeExplainer` needs a tree model directly, and
  calibration only rescales the probability, so the base model's feature
  attributions are still a faithful explanation of the score. One-hot
  columns from a single categorical feature (e.g. `income_type`) are summed
  back into one attribution under the original column name before taking
  the top 5, so the report shows human-readable feature names, not encoded
  dummy-column names.
- **`rules.yaml`: every rule is `verified: false`, and `source_regulation`
  cites only general guidance documents, never a specific clause/circular
  number** — per the brief's explicit "never invent circular or clause
  numbers" instruction. These 5 rules are illustrative starting points, not
  a compliance-verified ruleset; a team member must check each against the
  current RBI Master Directions before this vertical is trusted for
  anything beyond the class demo.
- **`manager_config.yaml`'s grey band (0.35–0.65) is deliberately wider than
  the 0.5 reporting threshold** used for the model report's confusion
  matrix — auto-deciding a loan should require a clearly one-sided score,
  not a bare majority; most borderline cases are meant to escalate.
- **Trained model artifacts (`model/artifacts/*.joblib`) are gitignored**,
  not committed — they're fully reproducible from `train.py` given the
  (also gitignored, must be downloaded from Kaggle) CSV and the fixed seed
  (42). Keeps the repo free of binary blobs and avoids the artifacts
  silently going stale relative to the training code.
- **20 real sample cases ran end to end** via
  `verticals/loan/run_samples.py`: decisions, reason codes and confidence
  bands all populated correctly, `verify_chain()` passed, and `replay()`
  reproduced the logged decision. See `docs/loan_model_report.md` for the
  actual AUC/KS/Brier numbers from this run (not estimated).
- **No `core/` changes were needed** to add this vertical — confirms the
  Phase 2 contracts hold for a real model + real rules, not just the dummy
  fixture.

## Phase 4a — KYC/AML vertical (2026-09-24)

- **Data is entirely synthetic** (`data_gen.py`, seed `4242`): fabricated
  applicant names, PEP list, sanctions list, and a `high_risk_label` target
  that's a documented function of the same risk signals plus noise — not a
  real fraud outcome. This vertical has no public reference dataset (unlike
  loan), so per the brief this had to be generated, not downloaded; kept
  deterministic and tested for it (`test_data_generator_is_deterministic`)
  so replay/audit stay meaningful across runs.
- **A small fraction of synthetic applicants are deliberately given a name
  that matches the PEP/sanctions lists** (2% / 1%), rather than relying on
  pure chance, so the hard-flag rules have real hits to exercise in tests
  and the sample run — `run_samples.py` forces at least one of each into
  its sample for the same reason.
- **Same LightGBM+XGBoost+SHAP model shape as the loan vertical**, reusing
  the identical calibration approach (`FrozenEstimator` + isotonic,
  prefit on a held-out training slice) — deliberately not inventing a new
  modeling pattern per vertical, since the whole point is that only the
  adapter/model/rules/config differ, not the approach.
- **`rules.yaml`: sanctions match is `hard`+`reject`, PEP match is
  `hard`+`escalate`** (enhanced due diligence, not automatic rejection —
  a PEP isn't necessarily disqualifying, just requires a human look). Both
  still `verified: false` with only general-guidance citations, same as
  loan's rules.
- **The model is intentionally somewhat redundant with the hard rules** —
  sanctions/PEP hits always override the score via the Manager's fixed
  precedence. The model's actual job is catching residual risk in cases
  that pass screening but still look weak (poor document quality, high
  device risk, velocity spikes). Documented in
  `verticals/kyc_aml/README.md` so this isn't mistaken for a design flaw.
- **AUC ~0.66–0.68 on the synthetic test split** — lower than loan's 0.756,
  expected given a smaller synthetic dataset (5,000 rows vs. 307,511) with
  a noisier, non-empirical label. Documented in
  `docs/kyc_aml_model_report.md` as a pipeline-correctness check, not a
  real-world performance claim.
- **20 sample cases (including forced sanctions/PEP hits) ran end to end**:
  correct reject/escalate outcomes for the forced hits, `verify_chain()`
  passed, `replay()` reproduced the logged decision.
- **No `core/` changes were needed.**

## Phase 4b — Credit card/BNPL vertical (2026-09-24)

- **Dataset: Kaggle `mlg-ulb/creditcardfraud`** (chosen with the user rather
  than assumed) — 284,807 real anonymized European transactions, 492 frauds.
  Unlike loan and KYC/AML, this dataset's 28 features (`V1..V28`) are PCA
  components with no recoverable human-readable meaning (anonymized by the
  dataset's publisher, not by us).
- **`rules.yaml` for this vertical only covers `amount`.** Writing a rule
  against `V14` or any other PCA component would mean fabricating a
  business justification for an opaque number — that's exactly the kind of
  invented-authority problem the brief's "never invent clause numbers"
  instruction is guarding against, just one level removed (inventing rule
  *meaning* rather than a citation). The model is allowed to use those
  columns opaquely; the compliance rules engine is not.
- **No velocity-style feature, unlike KYC/AML** — this dataset has no
  customer/session identifier, so a cross-transaction feature isn't
  supportable by the data. Left out rather than fabricated an identifier.
- **Preprocessor for this vertical is numeric-only** (no categorical
  `ColumnTransformer` branch) — first vertical without any categorical
  features, confirms the shared model-plumbing pattern degrades gracefully
  rather than assuming every vertical has categoricals.
- **Metrics are meaningfully stronger than loan/KYC-AML**: calibrated
  LightGBM AUC 0.9357, KS 0.8433, Brier 0.0009. Expected — this is a real,
  cleanly-labeled fraud dataset with an unambiguous outcome, unlike
  KYC/AML's synthetic label or loan's inherently noisier credit-risk task.
- **20 sample cases (2 forced known-fraud rows) ran end to end**: one fraud
  case auto-rejected (prob 0.90, high confidence), the other escalated
  (prob 0.64, low confidence — correctly not auto-decided at that
  confidence level). `verify_chain()` passed, `replay()` reproduced the
  logged decision.
- **No `core/` changes were needed** — fourth vertical, same unchanged
  Analyst/Compliance/Manager/Audit agents, now proven across a real
  imbalanced-classification dataset with zero categorical features and no
  entity identifier, the most structurally different of the three real/
  synthetic datasets used so far.

## Phase 4c — Insurance claims vertical (2026-09-24)

- **Dataset: Kaggle `shivamb/vehicle-claim-fraud-detection`** (chosen with
  the user) — 15,420 claims, `FraudFound_P` target, ~6% positive rate.
  Interpretable columns, unlike BNPL's anonymized PCA features.
- **Several source columns are pre-binned strings, not raw numbers** (e.g.
  `PastNumberOfClaims`: "none"/"1"/"2 to 4"/"more than 4"). Each bucket is
  mapped to a documented numeric midpoint (`adapter.py`'s `_*_MIDPOINT`
  dicts) purely so `rules.yaml` can threshold on them the same way the
  other verticals threshold on raw numbers. This is a lossy simplification
  (a bucket loses its internal spread) — acceptable per "keep feature
  engineering simple," and the model still also sees the raw bucket as a
  category, so it isn't solely reliant on the midpoint.
- **`rules.yaml`: early claim (< 8 days after policy start) is `hard`+
  `escalate`** — this is one of the most well-established real insurance-
  fraud heuristics (a claim filed almost immediately after coverage starts
  is inherently suspicious), used here structurally the same way loan's
  DTI rule or BNPL's amount rule are: a threshold on an interpretable
  field, cited only generally, `verified: false`.
- **`INS-NOEVIDENCE-001` is this project's first compound rule condition
  in production use** (`all: [police_report_filed == false, witness_present
  == false]`) — exercises the `all`/`any`/`not` combinators from Phase 2's
  rule engine beyond the single-leaf conditions used so far.
- **20 sample cases (2 forced known-fraud rows) ran end to end. One forced
  fraud case was auto-approved** (low score, no hard flag triggered) — a
  genuine false negative, left in the checkpoint report rather than
  filtered out, since the point of this project is an honest decision-
  support pipeline, not a claim that either the model or the rules catch
  everything. `verify_chain()` passed, `replay()` reproduced the logged
  decision for the last case run.
- **No `core/` changes were needed** — all four verticals now built, same
  unchanged Analyst/Compliance/Manager/Audit agents throughout. This is the
  claim Phase 5's structural-parity test formalizes next.

## Phase 5 — Structural parity and demo (2026-09-24)

- **`Orchestrator` gained `run_case_with_detail()` returning a `CaseResult`
  (risk + compliance + decision), alongside the existing `run_case()`
  (decision only).** This is a `core/` change, but an additive,
  vertical-agnostic one — needed so the Streamlit demo can show the
  intermediate risk score and compliance flags, not just the final
  decision. `run_case()` is now a one-line wrapper around it, so no
  existing caller (tests, `run_samples.py`) needed to change.
- **`tests/test_parity.py` checks `type(x) is <core class>`, not
  `isinstance`** — deliberately stricter, to catch a hypothetical future
  per-vertical subclass that would technically satisfy `isinstance` while
  still being the kind of structural change the brief says must be a
  stop-and-report moment.
- **Found via the Streamlit app, not the test suite: `pandas.DataFrame
  .iloc[i]` can return raw `numpy.bool`/`numpy.int64` scalars for some
  columns, where `.iterrows()` (used everywhere in the existing test
  suite) happens to box them to native Python types first.**
  `CaseRecord.model_dump(mode="json")` can't serialize a bare numpy scalar,
  so this crashed the demo app on the loan vertical's `doc3_provided`
  field (`FLAG_DOCUMENT_3 == 1`) the moment a case was built via `.iloc[]`
  instead of `.iterrows()`. Fixed with explicit `bool(...)` casts in
  `verticals/loan/adapter.py`; the other three verticals' adapters were
  checked directly and were already safe. Added a regression test
  (`test_case_from_iloc_row_access_has_no_numpy_leaks_and_serializes`) that
  exercises `.iloc[]` specifically, since the existing tests' exclusive use
  of `.iterrows()` is exactly what let this ship unnoticed through 59
  passing tests. This is the kind of bug that only surfaces once something
  actually drives the pipeline from outside the test suite — worth noting
  for the report as a reason the brief asked for a working demo, not just
  tests.
- **`docs/parity_report.md`**: what changed vs. what stayed the same per
  vertical, the real model metrics side by side, and every cross-vertical
  finding from Phases 2–5 in one place.
- **`app/streamlit_app.py`**: vertical + case picker, case record, risk
  score + confidence band, SHAP bar chart, compliance flags, decision with
  reason codes, and an audit trail table with live `verify_chain()` status
  and a `replay()` button. The only file in the project that imports all
  four verticals by name (a `VERTICALS` registry) — expected, since
  something has to know they all exist to offer a picker; everything the
  registry wires up underneath is the same shared `core/` code.
- **`docs/project_writeup.md`**: the project write-up tying architecture,
  phase-by-phase outcomes, results and known limitations together for the
  final report.
