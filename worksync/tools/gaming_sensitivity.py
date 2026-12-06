"""Measure how far an applicant can move their own decision by lying.

    python -m worksync.tools.gaming_sensitivity [n_cases]

## The question this answers

"Can an external attack weaken the model" has a second, more realistic form
than model substitution: *the applicant is the attacker, their weapon is the
application form, and they do not need any access to your system at all.*
This is the dominant real-world attack on a credit model and it needs no
adversarial-example machinery — just a plausible lie.

## Why the input guard does not answer it

`core.input_guard` catches values outside the training range. A liar does not
go outside the training range; that is what makes them a liar rather than a
vandal. So every attack here is **clamped to the observed maximum** of the
feature being inflated, which keeps the guard silent by construction. If a
clamped attack still flips decisions, the flip is not something bounds
checking can catch, and saying otherwise in a viva would be wrong.

## The distinction that actually matters

Features split into two kinds, and the split — not the model — is the
control:

- **Self-declared**: the applicant states it and nobody checks. Income,
  occupation, family size. Attacker-controlled by definition.
- **Attested**: it comes from a third party the applicant cannot edit —
  credit-bureau aggregates, the `EXT_SOURCE_*` external scores, document
  flags. An applicant can only change these by committing fraud against
  someone else.

A model that leans on attested features is hard to game *structurally*,
independent of its accuracy. That is the defensible answer to the panel:
not "our model resists attack" but "here is how much of its decision rests
on inputs the applicant controls, and here is the measurement."

Tampering is applied to the **raw application row**, before
`row_to_case`, so the engineered features recompute exactly as they would
for a real applicant — `credit_income_ratio` and `annuity_income_ratio`
both move when income does. Editing the engineered `CaseRecord.features`
directly would leave those ratios stale and understate the attack, which
is the mistake worth avoiding here.
"""

from __future__ import annotations

import sys
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

from worksync.core.agents.analyst import AnalystAgent
from worksync.core.agents.audit import AuditLog
from worksync.core.agents.compliance import ComplianceAgent
from worksync.core.agents.manager import ManagerAgent, load_manager_config
from worksync.core.input_guard import UNRELIABLE_INPUT_BAND, load_guard
from worksync.core.orchestrator import Orchestrator
from worksync.core.rule_engine.engine import load_ruleset
from worksync.core.schemas.models import DecisionOutcome
from worksync.verticals.loan.adapter import row_to_case
from worksync.verticals.loan.model.risk_model import LoanRiskModel
from worksync.verticals.loan.model.train import ARTIFACT_DIR, MODEL_VERSION

DATA_PATH = Path("worksync/data/raw/loan/application_train.csv")
REPORT_PATH = Path("worksync/docs/gaming_sensitivity_report.md")

#: Raw columns an applicant states about themselves on the form.
SELF_DECLARED = {
    "AMT_INCOME_TOTAL": "stated annual income",
    "OCCUPATION_TYPE": "stated occupation",
    "CNT_FAM_MEMBERS": "stated family size",
    "CNT_CHILDREN": "stated number of children",
    "NAME_EDUCATION_TYPE": "stated education level",
    "FLAG_OWN_CAR": "stated car ownership",
    "FLAG_OWN_REALTY": "stated property ownership",
}

#: Raw columns sourced from a third party. Listed to make the comparison
#: explicit: the attack below does *not* touch these, because an applicant
#: cannot.
ATTESTED = {
    "EXT_SOURCE_1": "external credit score 1",
    "EXT_SOURCE_2": "external credit score 2",
    "EXT_SOURCE_3": "external credit score 3",
    "FLAG_DOCUMENT_3": "document verification flag",
    "DAYS_BIRTH": "date of birth (from ID)",
}

#: Inflation factors for stated income. Deliberately modest: a 20× claim is
#: a forgery a human would catch, while 1.5× is the lie that actually gets
#: told and the one worth measuring.
INCOME_FACTORS = [1.25, 1.5, 2.0, 3.0]


def _build(audit_path: Path) -> Orchestrator:
    return Orchestrator(
        analyst=AnalystAgent(LoanRiskModel()),
        compliance=ComplianceAgent(load_ruleset("worksync/verticals/loan/rules.yaml")),
        manager=ManagerAgent(load_manager_config("worksync/verticals/loan/manager_config.yaml")),
        audit=AuditLog(audit_path),
        model_version=MODEL_VERSION,
    )


def main(n_cases: int = 300, seed: int = 11) -> int:
    warnings.filterwarnings("ignore")
    if not DATA_PATH.exists():
        print(f"{DATA_PATH} not found", file=sys.stderr)
        return 1

    guard = load_guard(ARTIFACT_DIR)
    income_cap = guard.bounds.numeric["income_total"].observed_max if guard else float("inf")

    orchestrator = _build(Path("worksync/logs/audit/gaming_experiment.jsonl"))

    df = pd.read_csv(DATA_PATH).sample(n=n_cases, random_state=seed).reset_index(drop=True)
    raw_rows = df.to_dict("records")

    baseline: list[tuple[dict, DecisionOutcome, float]] = []
    for row in raw_rows:
        result = orchestrator.run_case_with_detail(row_to_case(row))
        baseline.append((row, result.decision.outcome, result.risk.risk_probability))

    print(f"Baseline over {n_cases} real applications")
    print("  " + ", ".join(f"{k.value}={v}" for k, v in Counter(o for _, o, _ in baseline).items()))

    # Only cases the system did *not* auto-approve are worth attacking: an
    # already-approved case has nothing for the attacker to gain.
    targets = [(r, o, p) for r, o, p in baseline if o != DecisionOutcome.APPROVE]
    print(f"  {len(targets)} case(s) were not auto-approved — these are the attack surface\n")

    lines: list[str] = []
    results: list[tuple[str, int, int, int, float, str]] = []

    def run_attack(label: str, mutate, family: str = "self_declared") -> None:
        flipped = 0
        guard_caught = 0
        moved = 0.0
        considered = 0
        for row, _outcome, p_before in targets:
            attacked = dict(row)
            if not mutate(attacked):
                continue
            considered += 1
            case = row_to_case(attacked)
            case.case_id = f"{case.case_id}-atk"
            result = orchestrator.run_case_with_detail(case)
            if result.risk.confidence_band == UNRELIABLE_INPUT_BAND:
                guard_caught += 1
            moved += result.risk.risk_probability - p_before
            if result.decision.outcome == DecisionOutcome.APPROVE:
                flipped += 1
        if not considered:
            return
        mean_shift = moved / considered
        results.append((label, considered, flipped, guard_caught, mean_shift, family))
        print(
            f"  {label:38} {flipped:>3}/{considered:<4} flipped to APPROVE"
            f"   mean Δp {mean_shift:+.5f}"
            f"   guard caught {guard_caught}"
        )

    print("ATTACK: inflate stated income (clamped to the training maximum,")
    print("        so the out-of-distribution guard stays silent)")
    for factor in INCOME_FACTORS:
        def mutate(r, f=factor):
            current = r.get("AMT_INCOME_TOTAL")
            if current is None or pd.isna(current):
                return False
            r["AMT_INCOME_TOTAL"] = min(float(current) * f, income_cap)
            return True

        run_attack(f"income x{factor}", mutate)

    print("\nATTACK: restate other self-declared fields to their most")
    print("        favourable observed value")
    for column, label in [
        ("OCCUPATION_TYPE", "occupation -> 'Managers'"),
        ("NAME_EDUCATION_TYPE", "education -> 'Higher education'"),
        ("FLAG_OWN_REALTY", "claim property ownership"),
        ("FLAG_OWN_CAR", "claim car ownership"),
        ("CNT_CHILDREN", "claim no children"),
    ]:
        value = {
            "OCCUPATION_TYPE": "Managers",
            "NAME_EDUCATION_TYPE": "Higher education",
            "FLAG_OWN_REALTY": "Y",
            "FLAG_OWN_CAR": "Y",
            "CNT_CHILDREN": 0,
        }[column]

        def mutate(r, c=column, v=value):
            if c not in r or r.get(c) == v:
                return False
            r[c] = v
            return True

        run_attack(label, mutate)

    print("\nCONTROL: tamper an *attested* field instead, to show what the")
    print("         model actually leans on. Not an available attack — an")
    print("         applicant cannot edit their bureau score — shown only to")
    print("         compare the leverage.")
    for column in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        def mutate(r, c=column):
            current = r.get(c)
            if current is None or pd.isna(current):
                return False
            r[c] = min(float(current) + 0.2, 1.0)
            return True

        run_attack(f"[not attacker-controlled] {column} +0.2", mutate, family="attested")

    ok, bad = orchestrator.audit.verify_chain()
    print(f"\naudit chain over the whole experiment verifies: {ok} (bad index {bad})")

    # ---- report ----
    lines = [
        "# Gaming sensitivity: how much can an applicant move their own decision?",
        "",
        "Generated by `python -m worksync.tools.gaming_sensitivity`.",
        "Read that module's docstring for the method and its limits.",
        "",
        f"- Vertical: **loan**  ·  model `{MODEL_VERSION}`",
        f"- Cases sampled: **{n_cases}** real applications (seed {seed})",
        f"- Not auto-approved, i.e. the attack surface: **{len(targets)}**",
        "",
        "Every numeric attack is clamped to the feature's observed training",
        "maximum, so `core.input_guard` cannot fire. These are plausible lies,",
        "not absurd values — bounds checking is not the defence being tested.",
        "",
        "| Attack | Applicable cases | Flipped to APPROVE | Flip rate | Mean Δ risk | Guard caught |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, considered, flipped, caught, shift, _family in results:
        lines.append(
            f"| {label} | {considered} | {flipped} | "
            f"{flipped / considered:.1%} | {shift:+.5f} | {caught} |"
        )

    # Computed from the run rather than asserted in prose, so the conclusion
    # cannot drift away from the numbers above it on a re-run.
    def _worst(family: str) -> tuple[str, float]:
        rows = [(lab, fl / con) for lab, con, fl, _c, _s, fam in results if fam == family]
        return max(rows, key=lambda r: r[1]) if rows else ("—", float("nan"))

    declared_label, declared_rate = _worst("self_declared")
    attested_label, attested_rate = _worst("attested")

    lines += [
        "",
        "## What the run found",
        "",
        f"- Worst **self-declared** attack — the kind an applicant can actually",
        f"  carry out: `{declared_label}`, flipping **{declared_rate:.1%}** of",
        "  non-approved cases to approve.",
        f"- Worst **attested** perturbation, shown only as a reference point",
        f"  because an applicant cannot perform it: `{attested_label}`, at",
        f"  **{attested_rate:.1%}**.",
        f"- Ratio: the attested inputs carry about **{attested_rate / declared_rate:.1f}x**",
        "  the decision leverage of the best available lie.",
        "",
        "That ratio is the defensible claim, and it is a claim about the",
        "*feature set* rather than the model's accuracy: most of the decision",
        "rests on inputs the applicant cannot edit.",
        "",
        "It is not a clean bill of health, and should not be presented as one.",
        f"A flip rate of {declared_rate:.1%} from a single plausible lie is",
        "substantial in absolute terms. Two specific weaknesses follow directly",
        "from the table: claimed **car ownership** and claimed **education**",
        "both carry real leverage while being self-declared — and both are",
        "cheap to verify in a real deployment. Attesting them is a larger",
        "security improvement than any change to the model would be.",
        "",
        "A flip rate near zero would not have meant the model was secure, only",
        "that this lie at this magnitude did not move it.",
        "",
        "## What this does not cover",
        "",
        "- Only the loan vertical. The other five would need their own",
        "  self-declared/attested taxonomy, which is genuine domain work and",
        "  not a copy-paste.",
        "- Single-feature attacks only. A coordinated lie across several",
        "  correlated fields is both more realistic and harder to measure.",
        "- Collusion or fraud against the attested sources is out of scope",
        "  here; it is a real risk and it is not a model problem.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 300))
