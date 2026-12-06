# Security model

What WorkSync.AI defends against, how, and — at least as important — what it
does not defend against. Written for the question the midterm panel asked:
*how do you know an external attack can't weaken your models?*

The short answer is that "weaken the model" turned out to be the wrong frame.
The serious exposures in a system like this are not about degrading model
accuracy at all. Three of the four controls below exist because the
investigation found something concrete, and the most severe finding had
nothing to do with machine learning.

---

## 1. Threat model

Who could attack this, and with what.

| Attacker | Access they have | What they want |
|---|---|---|
| **Applicant** | The application form, nothing else | A favourable decision |
| **Operator / insider** | The running app, the repo working tree | A specific case decided a specific way, without it showing |
| **Host-level attacker** | Write access to the artifact directory | Code execution, or a silently substituted model |
| **Auditor-facing forgery** | Write access to the audit log | A record that says something different from what happened |

Two things explicitly **out of scope**, stated so the boundary is honest
rather than implied:

- **Network and deployment security.** This runs as a local Streamlit app
  with no authentication, no TLS and no multi-tenancy. Nothing here makes it
  safe to expose on a public address, and it should not be.
- **Fraud against the attested data sources.** If a credit bureau is fed bad
  data upstream, this system faithfully consumes it. That is a real risk and
  it is not a model problem.

---

## 2. The most severe finding: model files are executable code

**`joblib.load()` is `pickle.load()` underneath, and unpickling is not
reading data — it is running a program.**

A pickle stream is a sequence of opcodes for a small stack machine. One of
them, `REDUCE`, calls a callable that the stream itself names. So a
`.joblib` file is executable code wearing a data extension, and

```python
joblib.load(artifact_dir / "lgbm_base.joblib")
```

is "execute whatever is in this file". Before Phase 7 the project did this
**18 times** with no verification — three artifacts × six verticals.

This reframes the panel's question sharply. An attacker who can write to
`model/artifacts/` does not need to weaken anything. They replace the file,
and loading it runs their code. No adversarial-example theory required, no
gradient access, no knowledge of LightGBM.

### The control: a sealed manifest, verified before loading

`worksync/core/integrity.py`. Each vertical's artifacts are digested into a
SHA-256 manifest, checked before anything is unpickled, and a mismatch raises
`IntegrityError` instead of loading.

The mechanism is ordinary. **Where the manifest lives is the whole design.**

A manifest sitting next to the files it describes stops nothing: an attacker
rewriting `lgbm_base.joblib` rewrites `manifest.sha256` in the same breath
and the check passes. Integrity checking only has force when the expected
digest comes from somewhere the attacker cannot quietly write.

So:

```
worksync/verticals/loan/model/
├── artifacts/              ← the binaries (~3 MB per vertical)
│   ├── lgbm_base.joblib
│   ├── preprocessor.joblib
│   └── feature_bounds.json
└── artifacts.sha256        ← the trust anchor
```

**Tampering with an artifact makes the check fail; tampering with the
manifest to match shows up as a tracked diff in code review.** The attacker
has to beat both, and the second one has a human in it.

#### This property was weakened, deliberately, to deploy

Originally `.gitignore` excluded the whole `artifacts/` directory while
tracking `artifacts.sha256`, so the digests were under version control and
the binaries were not — the anchor sat *outside* the thing it sealed, which
is the strongest form of this arrangement.

Deployment broke that. A hosted instance cannot train its own models: the
training data is 2.7 GB that does not ship. So the artifacts are now tracked
too, and both the binaries and their digests live in the same repository.

What is lost: an attacker who can write to the repo no longer has to touch
two differently-protected places. What survives: they must still produce a
*consistent* change across two tracked files in one commit, so the
substitution is not silent, and `--check` still fails on any mismatch
between them. The honest summary is that the control went from "the anchor is
somewhere the artifact's author cannot reach" to "the anchor and the artifact
must be falsified together, in public". That is weaker, and it is the price
of being deployable at all. Signing the manifest with a key held outside the
repository — already listed in §7 — would restore the stronger property.

`train.py` re-seals as its last step, so a retrain that changes the model
necessarily produces a reviewable diff.

### Say this honestly

An attacker with commit access defeats it. **Content integrity is not
authentication.** The defensible claim is *"silent substitution is impossible
and tampering leaves evidence"*, not *"the model cannot be replaced"*. The
next step up would be signing the manifest with a key that is not in the
repo; that is the right answer for a real deployment and is not implemented
here.

`test_rewriting_the_manifest_changes_the_recorded_digest` encodes this
limitation as an executable statement rather than a comment.

---

## 3. Inputs were type-checked but not sanity-checked

`CaseRecord.model_validate` checks **types**, not **plausibility**. Before
Phase 7, `income_total = 1e20` was a perfectly valid case: a float where a
float was expected.

The model scores it and returns a confident probability, because **a
gradient-boosted tree does not extrapolate**. It routes the value down
whichever split path it falls on and reports that leaf as if it had seen a
thousand such applicants. The output is indistinguishable from a real
prediction. There is no uncertainty signal in it at all.

A detail worth knowing, because it is counter-intuitive and a panelist may
probe it: inflating income to `1e20` **did not change the probability at
all** (0.0286 → 0.0286). Trees split on thresholds, so any value past the
largest threshold lands in the same leaf. But `ext_source_2 = -5` *did* move
the score (0.0286 → 0.0437). Absurd inputs are not reliably *ineffective* —
they are reliably *unexamined*.

### The silent one: unseen categorical values

Every preprocessor here is built with
`OneHotEncoder(handle_unknown="ignore")`. An unrecognised category does not
raise — it becomes an **all-zeros row**, i.e. "no information", and the model
scores it against whatever that implies.

`occupation_type = "Astronaut"` produced no error, no warning, and no log
entry anywhere. The guard compares against the encoder's own fitted
`categories_`, so the check cannot drift out of step with the model.

### The control, and the design choice inside it

`worksync/core/input_guard.py`. Bounds are fitted from the data each model
was actually trained on (`python -m worksync.tools.fit_input_bounds`) and
stored as `feature_bounds.json` **inside the sealed artifact directory** —
bounds an attacker can widen are not a control.

A finding does **not** reject the case and does not override the Manager. It
sets the confidence band to `unreliable_input`, which every vertical lists
in its `escalate_on_confidence_bands`, so the Manager's rule — a band we
cannot vouch for escalates, whatever the score says — routes the case to a
human.

This was chosen over adding a branch to the Manager. The Manager's
precedence order is fixed in code precisely so the authority model stays
auditable, and "out-of-distribution input" is not a new kind of authority
question: it is a statement that the score is untrustworthy, which is exactly
what a confidence band is for. **The guard required no change at all to the
decision logic.**

### The bug that taught the most

The first version gated on **percentiles** (p0.1–p99.9). It flagged the very
first real row of the insurance dataset: `deductible = 300`, which is the
observed minimum and sits below p0.1 = 400 because that product tier is rare.

A guard that rejects values the model provably saw is miscalibrated, and no
amount of slack tuning fixes a category error. The gate is now

```
[observed_min − margin, observed_max + margin]    margin = slack × (p99.9 − p0.1)
```

**Boundary from the observed range** — so false positives on
in-distribution data are impossible by construction rather than by tuning.
**Scale from the percentiles** — a robust span that is not itself inflated by
the outliers being measured against, which `max − min` would be.

### The bug that mattered more

The second version checked `value is None` for missing data. That is correct
for hand-built dicts and **wrong for anything that has been through pandas**,
where a missing cell arrives as float `nan`.

The consequences were silent and specific. `math.isfinite(nan)` is `False`,
so every applicant with no credit-bureau record was reported as having
injected a non-finite value. `str(nan)` is `"nan"`, in no encoder's
vocabulary, so every applicant who left occupation blank was reported as
submitting an unseen category.

**Measured false-positive rate on the loan vertical's own training data:
48.6%.** The guard would have escalated roughly half of all genuine
applications — which in practice means it gets switched off within a week.

| | before | after |
|---|---:|---:|
| False positives, 12,000 in-distribution cases | 1,587 (13.2%) | **1 (0.01%)** |
| Attack cases detected (4 classes) | 4/4 | **4/4** |

The generalisable lesson, and the one worth saying out loud in a viva:
**a safety control whose false-positive rate has not been measured on real
data is not known to be a safety control.** Missingness is pervasive and
legitimate in BFSI data — every preprocessor here imputes it deliberately —
so treating absence as adversarial is precisely backwards.

### Limitation: the bounds are univariate

Each feature is checked on its own. A case whose every individual value is
ordinary but whose *combination* never occurs — a 22-year-old with 30 years
of employment — passes. Catching that needs a joint density estimate or
cross-feature rules. This guard answers *"is this input impossible?"*, not
*"is this input well-supported?"*

---

## 4. The audit log recorded version strings, not content

`AuditEntry` stored `ruleset_version: "0.2.0"` as a **self-reported string**.
Edit a threshold in `rules.yaml` without bumping that string, and the log
still claims 0.2.0 ran. The hash chain protected the log's own history while
nothing bound a decision to the actual rules that produced it.

That is the realistic insider change: not forging a log entry, but making the
log *truthfully record a lie*.

### The control

Schema 1.1.0 adds two content digests to every entry:

- `ruleset_digest` — SHA-256 of the `rules.yaml` **file as loaded**, taken
  over raw bytes rather than the parsed structure. A comment change alters it,
  intentionally: the auditable unit is "the file that was deployed", and a
  comment explaining why a threshold is 0.35 is part of the rule's meaning in
  a regulated review.
- `model_digest` — SHA-256 of the artifact manifest, i.e. an identifier for
  the exact set of model binaries that scored the case.

### The trap this hit, which is worth knowing generally

**A hash chain commits to a *serialization*, so any schema change is a
breaking change unless the hashing is version-aware.**

Adding two fields changed the JSON that gets hashed. Every one of the 1,083
pre-existing audit entries would have failed verification the moment the
schema grew — the project's central auditability claim would have become
quietly false for all history.

`_hash_entry` therefore excludes the 1.1.0 fields when re-hashing an entry
whose own `schema_version` is `1.0.0`. The rule is simply *hash the fields
that existed when the entry was written*.

One operational consequence, found by a running app rather than by a test:
`AuditEntry` sets `extra="forbid"`, so code from *before* the schema change
cannot read logs written *after* it — it raises rather than ignoring the
unknown fields. A long-running process started before an upgrade will crash
on the first new entry it reads, which is what happened to the Streamlit
app here. For an audit record that strictness is the right default (silently
dropping fields you do not understand is how audit trails quietly become
wrong), but it means **upgrade order matters**: restart readers after
changing the schema.

All **1,083** pre-existing 1.0.0 entries still verify. Better than that,
several logs now hold **mixed chains** — 1.0.0 entries written before the
change followed by 1.1.0 entries written after it, in one continuous
hash chain — and `verify_chain()` returns true across the join. New entries
do commit to the digests, so an attacker cannot strip a digest and keep a
valid chain.

---

## 5. Can an applicant lie their way to approval?

This is the attack the panel probably had in mind, and the one the controls
above deliberately do **not** address. Measured in
[`gaming_sensitivity_report.md`](gaming_sensitivity_report.md); method in
`worksync/tools/gaming_sensitivity.py`.

The method matters in two respects:

1. **Every attack is clamped to the feature's observed training maximum**, so
   the input guard cannot fire. A liar does not go outside the training range
   — that is what makes them a liar rather than a vandal. Bounds checking is
   not the defence being tested.
2. **Tampering is applied to the raw application row, before `row_to_case`**,
   so engineered features recompute as they would for a real applicant —
   `credit_income_ratio` and `annuity_income_ratio` both move when income
   does. Editing `CaseRecord.features` directly would leave those stale and
   understate the attack.

Features split into two kinds, and **the split, not the model, is the
control**:

- **Self-declared** — stated by the applicant, unverified. Income,
  occupation, education, car and property ownership. Attacker-controlled by
  definition.
- **Attested** — from a third party the applicant cannot edit. The
  `EXT_SOURCE_*` external scores, bureau aggregates, document flags.

### Result (loan vertical, 1,500 real applications, 117 not auto-approved)

| | best attack | flip rate |
|---|---|---:|
| Self-declared (achievable) | claim car ownership | **25.6%** |
| Attested (reference only) | `EXT_SOURCE_2` + 0.2 | **47.0%** |

The attested inputs carry roughly **1.8×** the decision leverage of the best
available lie. That is the defensible claim, and it is a claim about the
**feature set** rather than model accuracy: most of the decision rests on
inputs the applicant cannot edit.

**Do not present this as a clean bill of health.** A 25.6% flip rate from a
single plausible lie is substantial. The table points at two specific
weaknesses — claimed **car ownership** and claimed **education** both carry
real leverage while being self-declared, and both are cheap to verify in a
real deployment. **Attesting them is a larger security improvement than any
change to the model would be.**

---

## 6. Upload limits

`parse_uploaded_file` accepted any file and handed it to `pd.read_csv`. Caps
are now 8 MiB, 1,000 rows, 500 columns.

Three details that are the actual content of this control:

- **Size is checked before parsing.** Both `json.load` and `pd.read_csv`
  materialise the whole file, so a limit applied to the parsed result is
  enforced after the harm.
- **`nrows` caps the parse itself** rather than truncating afterwards, so an
  enormous CSV is never fully read.
- **Over-size is rejected, never silently truncated.** Scoring the first
  thousand rows of a ten-thousand-row file and reporting success would mean
  the operator believes cases were decided that never were — a correctness
  failure dressed as a resource limit.

The column cap exists because the fuzzy vertical detector compares every
uploaded column against every vertical's expected columns.

---

## 6a. Escalations now go somewhere

Every control above ends in "escalate to a human", and until the reviewer
queue existed that human did not. The decision was logged and the case
stopped — a control whose output nobody acts on is a control in name only.

`worksync/core/review.py` closes that loop, and two of its design choices
are security-relevant rather than merely functional:

- **The queue is derived from the audit log, never stored.** A separate
  queue table would be a second source of truth about what happened to a
  case, and a crash between "record the review" and "update the queue"
  would leave them disagreeing — at which point the audit log, the thing
  this project stakes its regulatory claim on, is no longer authoritative.
  Deriving the queue makes that class of bug unrepresentable.
- **A review is appended, not applied.** The Manager's original decision
  stays in the log untouched and the review is a new hash-chained entry
  beside it. That is required for an append-only log, and it preserves a
  fact that mutation would destroy: *"the model escalated and a human
  approved"* is the signal that a threshold is wrong or a rule is
  misfiring. Storing only the final answer throws that away.

On overriding a hard compliance flag: the system permits it and records it
loudly rather than blocking it. Clearing a false positive is precisely what
escalation exists for, and a hard block would be worked around outside the
audit trail — strictly worse. So an override is captured as an explicit
list of the rules overridden, held to a higher justification bar
(40 characters rather than 15), and surfaced prominently wherever reviews
are shown. Making specific rules non-overridable (`overridable: false` on
`RuleDef`) is a reasonable extension and is deliberately not assumed.

**Stated plainly: `reviewed_by` is free text, so it is an attestation, not
an authenticated identity.** The app has no login, so the record shows who
someone *said* they were. Maker–checker separation of duties needs
authentication and is not implemented. This is the honest limit of the
control, and it is the first thing to fix in a real deployment.

## 7. What is still not defended

Listed because a sharp panelist will find these, and finding them yourself is
worth more than having them found for you.

| Gap | Why it matters | What would fix it |
|---|---|---|
| **The hash chain has no external anchor** | An attacker who rewrites the *whole* log can recompute every hash and produce a chain that `verify_chain()` accepts. Chaining detects edits to *part* of a log; it does not detect wholesale replacement. | Periodically publish the head hash somewhere append-only the app cannot write — a commit, a notarised timestamp, a second host. |
| **No authentication or authorisation** | Any user of the app is implicitly an operator *and* a reviewer. There are no roles, so "operator" and "attacker with the laptop" are the same principal, and the reviewer queue's `reviewed_by` is an unverified claim. | Real auth; role separation between submitting and reviewing. |
| **No maker–checker separation** | Nothing stops the person who submitted a case from reviewing it, or one reviewer from signing off every escalation unchallenged. | Authentication first, then a second-approver requirement for hard-flag overrides. |
| **The manifest is not signed** | Protects against silent substitution, not against someone with commit access. | Sign manifests with a key held outside the repo. |
| **Bounds are univariate** | Implausible *combinations* of plausible values pass. | Joint density estimate, or cross-feature rules in the existing rule engine. |
| **Gaming measured on one vertical** | Only loan has a self-declared/attested taxonomy. | Genuine domain work per vertical, not copy-paste. |
| **No rate limiting or replay protection** | Nothing stops the same case being submitted repeatedly to probe thresholds — which is how an attacker would *discover* the 0.20/0.80 grey band. | Per-entity submission limits. |
| **`replay()` re-scores with the *current* model, not the one that decided** | It loads whatever artifacts are on disk now and compares only `outcome` and `reason_codes`. So after a retrain it answers "would today's system reach the same verdict", not "is the logged decision reproducible" — and a probability that moved within a band replays as `True`. It therefore cannot detect model substitution; only the `model_digest` on the audit entry can. | Have `replay()` compare the entry's `model_digest` against the loaded artifacts and report *reproduced* / *diverged* / *different model* instead of a bare bool. |

The last one deserves emphasis because it undercuts an assumption the rest
makes: the measurements in §5 assume the attacker is guessing. An attacker
who can submit freely can **map the decision boundary empirically**, and then
needs only the smallest lie that crosses it rather than a large one.

---

## 8. Verifying all of this

```bash
python -m worksync.tools.seal_artifacts --check
```

```bash
python -m pytest worksync/tests/test_security.py -v
```

```bash
python -m worksync.tools.gaming_sensitivity 1500
```

84 tests cover these controls and the reviewer queue. Each is written against a property that, if it
quietly stopped holding, would leave a control that still looks present while
protecting nothing — which is how this class of mechanism usually fails.

Phase 10 is the worked example of that failure mode: `write_manifest` ran
*before* `metadata.json` was written, so the seal covered the previous run's
metadata. `--check` passed every time, because training is deterministic and
the stale digest kept matching — until a retrain genuinely changed the
metrics and a legitimate retrain looked like tampering. **A tripwire that
only passes while nothing changes is not a tripwire**, and no amount of
running `--check` would have revealed it. What found it was changing
something and watching the control react.
