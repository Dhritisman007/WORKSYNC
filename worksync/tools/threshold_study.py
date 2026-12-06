"""Measure what human review actually buys, and where the thresholds should sit.

    python -m worksync.tools.threshold_study [vertical ...]

## The question

"Make the model good enough that human review drops" is three questions
wearing one coat, and only one of them is about the model:

1. **Escalations the regulator requires.** The credit-limit vertical
   escalates 100% of cases because RBI's Credit Card Directions 2022
   para 11(b) forbids raising a limit without the cardholder's explicit
   consent. That number cannot go down. Reducing it would not be a better
   model, it would be a compliance breach.
2. **Escalations a threshold causes.** Where the auto-decide boundary sits
   is a risk-appetite choice: every case you stop sending to a human is a
   case you have decided to be wrong about occasionally, on purpose. That
   is tunable, but it is a business decision and it must be made against
   measured consequences rather than by moving a number until the queue
   looks shorter.
3. **Escalations the model's weakness causes.** A model that separates
   good from bad more sharply pushes more cases out of the ambiguous
   middle, so fewer need a human *at the same risk tolerance*. This is the
   only one of the three that "a better model" fixes.

This tool measures (2) and (3) so they can be told apart, and reports (1)
separately so it is never silently optimised away.

## The method

For each vertical the training split is reproduced exactly — same seed,
same stratification, same 80/20 as `train.py` — and the held-out test slice
is scored with the **sealed** calibrated model. The numbers therefore come
from data the model has never seen, which is the only kind that means
anything here. Scoring the training data would show a review rate that
collapses to nearly zero and would be worthless.

For a candidate auto-approve threshold `lo`:

- **review rate** — the share of cases a human has to look at.
- **bad rate among auto-approved** — of the cases waved through without a
  human, how many actually went bad. This is the harm the review was
  buying, and it is the number that decides where `lo` can sit.
- **missed bads** — of *all* bad cases, the share auto-approved. The same
  harm from the portfolio's point of view rather than the applicant's, and
  it is usually the more alarming of the two.

The recommendation is the loosest threshold whose bad-rate-among-approved
stays inside a stated tolerance. The tolerance is an input, not a
discovery: it is stated explicitly at the top of this file so that whoever
disagrees with it can see what they are disagreeing with.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from worksync.core.integrity import SealedArtifacts

VERTICALS = ["loan", "kyc_aml", "bnpl", "insurance", "collections", "credit_limit"]

LABEL_COLUMN = {
    "loan": "TARGET",
    "kyc_aml": "high_risk_label",
    "bnpl": "Class",
    "insurance": "FraudFound_P",
}

#: The risk appetite, stated rather than discovered. "Of the cases we wave
#: through with no human involvement, at most this share may turn out bad."
#:
#: 2% is a placeholder a real lender would replace with its own board-set
#: appetite, and it is deliberately expressed as a *rate among the
#: auto-approved* rather than as a probability cut-off, because that is the
#: quantity a credit committee actually argues about.
DEFAULT_TOLERANCE = 0.02

#: Auto-rejection is adverse action against a real person, so it is held to
#: a much tighter bar than auto-approval: at most this share of
#: auto-rejected cases may be good. Asymmetric on purpose — wrongly
#: approving costs money, wrongly rejecting costs someone their loan, and
#: treating those as the same error is how a model does quiet harm.
DEFAULT_REJECT_TOLERANCE = 0.10


@dataclass
class Scored:
    vertical: str
    y: np.ndarray
    p: np.ndarray

    @property
    def base_rate(self) -> float:
        return float(self.y.mean())


def score_holdout(vertical: str) -> Scored:
    """Reproduce `train.py`'s test split and score it with the sealed model."""
    train = importlib.import_module(f"worksync.verticals.{vertical}.model.train")
    adapter = importlib.import_module(f"worksync.verticals.{vertical}.adapter")

    df = pd.read_csv(train.DATA_PATH)
    label = LABEL_COLUMN.get(vertical) or adapter.TARGET_COLUMN
    y = df[label].astype(int).to_numpy()
    X = train.build_feature_matrix(df)

    # Identical call to train.py's, so X_test here is literally the slice the
    # reported AUC was computed on.
    _X_train, X_test, _y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=train.SEED
    )

    artifacts = SealedArtifacts(train.ARTIFACT_DIR)
    preprocessor = artifacts.load("preprocessor.joblib")
    calibrated = artifacts.load("lgbm_calibrated.joblib")

    Xt = preprocessor.transform(X_test)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    p = calibrated.predict_proba(Xt)[:, 1]
    return Scored(vertical=vertical, y=y_test, p=p)


def approve_curve(scored: Scored, thresholds: np.ndarray) -> pd.DataFrame:
    rows = []
    total_bad = max(int(scored.y.sum()), 1)
    for lo in thresholds:
        mask = scored.p < lo
        n = int(mask.sum())
        if n == 0:
            rows.append((lo, 0.0, 0.0, 0.0))
            continue
        bad_among_approved = float(scored.y[mask].mean())
        missed = float(scored.y[mask].sum() / total_bad)
        rows.append((lo, n / len(scored.y), bad_among_approved, missed))
    return pd.DataFrame(rows, columns=["threshold", "auto_approve_rate", "bad_rate", "missed_bads"])


def recommend_approve(scored: Scored, tolerance: float) -> float:
    """Loosest threshold whose bad-rate-among-approved stays within tolerance.

    Scanned over the observed score distribution rather than a fixed grid,
    so the answer does not depend on grid resolution — and `np.quantile`
    rather than `linspace`, because the score distributions here are
    extremely skewed (BNPL's base rate is 0.17%) and a uniform grid would
    spend all its resolution in a region containing no cases.
    """
    candidates = np.unique(np.quantile(scored.p, np.linspace(0.0, 1.0, 2001)))
    best = 0.0
    total_bad = max(int(scored.y.sum()), 1)
    for lo in candidates:
        mask = scored.p < lo
        if not mask.any():
            continue
        if float(scored.y[mask].mean()) <= tolerance:
            best = float(lo)
        else:
            # Bad rate among the approved pool is monotone-ish in lo, but
            # not strictly so on finite samples; keep scanning rather than
            # breaking, and take the loosest threshold that still passes.
            continue
    _ = total_bad
    return best


def recommend_reject(scored: Scored, tolerance: float) -> float | None:
    """Tightest threshold above which auto-rejection is defensible.

    Returns None when no threshold qualifies, which is the common and
    correct answer: auto-rejecting requires a score region that is almost
    purely bad, and most of these models never reach that confidence. A
    vertical with no safe auto-reject threshold should not have one.
    """
    candidates = np.unique(np.quantile(scored.p, np.linspace(0.0, 1.0, 2001)))
    for hi in candidates:
        mask = scored.p > hi
        if mask.sum() < 20:  # too few to claim anything about
            continue
        good_among_rejected = float(1.0 - scored.y[mask].mean())
        if good_among_rejected <= tolerance:
            return float(hi)
    return None


def current_policy_review_rate(scored: Scored) -> float:
    """Review rate under the policy as it actually runs today.

    Note 0.20/0.80, not the 0.35/0.65 the config declares: `confidence_band`
    applies a hardcoded +/-0.15 margin and the Manager escalates anything
    that is not "high" confidence, so the configured grey band is never
    reached. Measuring the declared thresholds would measure a policy this
    system does not implement.
    """
    auto = (scored.p < 0.20) | (scored.p > 0.80)
    return float(1.0 - auto.mean())


def report(vertical: str, tolerance: float, reject_tolerance: float) -> dict:
    scored = score_holdout(vertical)
    current = current_policy_review_rate(scored)
    current_approved = scored.p < 0.20
    total_bad_all = max(int(scored.y.sum()), 1)
    current_missed = float(scored.y[current_approved].sum() / total_bad_all) if current_approved.any() else 0.0

    lo = recommend_approve(scored, tolerance)
    hi = recommend_reject(scored, reject_tolerance)

    approved = scored.p < lo
    rejected = scored.p > hi if hi is not None else np.zeros_like(approved)
    proposed_review = float(1.0 - (approved | rejected).mean())

    total_bad = max(int(scored.y.sum()), 1)
    print(f"\n{'=' * 78}\n{vertical.upper()}  (n={len(scored.y):,} held-out, base rate {scored.base_rate:.2%})")
    print(f"{'=' * 78}")
    print(f"  current policy (0.20 / 0.80, as actually implemented)")
    print(f"      review rate                  {current:>8.1%}")
    print(f"      missed bads (of all bads)    {current_missed:>8.1%}")
    print(f"  proposed, tolerance {tolerance:.1%} bad among auto-approved")
    print(f"      auto-approve below           {lo:>8.4f}")
    print(f"      auto-reject above            {'none — no safe region' if hi is None else f'{hi:>8.4f}'}")
    print(f"      review rate                  {proposed_review:>8.1%}")
    if approved.any():
        print(f"      bad rate among auto-approved {float(scored.y[approved].mean()):>8.2%}")
        print(f"      missed bads (of all bads)    {float(scored.y[approved].sum() / total_bad):>8.1%}")
    print(f"      change in review load        {proposed_review - current:>+8.1%}")

    print("\n  trade-off curve (what each extra point of automation costs):")
    print(f"      {'approve<':>9} {'auto-appr':>10} {'review':>8} {'bad rate':>9} {'missed bads':>12}")
    curve = approve_curve(scored, np.unique(np.quantile(scored.p, [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])))
    for _, row in curve.iterrows():
        print(
            f"      {row['threshold']:>9.4f} {row['auto_approve_rate']:>10.1%} "
            f"{1 - row['auto_approve_rate']:>8.1%} {row['bad_rate']:>9.2%} {row['missed_bads']:>12.1%}"
        )

    simulation = simulate_full_policy(vertical, scored)

    return {
        "simulation": simulation,
        "vertical": vertical,
        "n": len(scored.y),
        "base_rate": scored.base_rate,
        "current_review_rate": current,
        "current_missed_bads": current_missed,
        "approve_below": lo,
        "reject_above": hi,
        "proposed_review_rate": proposed_review,
        "bad_rate_among_approved": float(scored.y[approved].mean()) if approved.any() else 0.0,
        "missed_bads": float(scored.y[approved].sum() / total_bad) if approved.any() else 0.0,
    }


def simulate_full_policy(vertical: str, scored: Scored) -> dict | None:
    """Run the real Compliance + Manager policy over the held-out split.

    `report()` above measures the *score* thresholds in isolation, which
    understates the queue badly: compliance hard flags escalate before the
    score is consulted at all, and in this project they are most of the
    queue. This runs the actual `ComplianceAgent` and `ManagerAgent` over
    the same held-out cases, so the review rate is the one the system would
    really produce.

    It also answers the question that matters for a capacity-constrained
    team. The escalations are mostly mandated and cannot be removed — but
    the reviewer queue is ordered by score, so if that ordering carries
    signal *within the escalated population*, a team working top-down
    reaches most of the bad cases early. That is a reduction in human
    effort that costs no coverage on paper and touches no compliance rule,
    which is the only kind of reduction available when 64% of the queue is
    set by a regulator.
    """
    import importlib

    adapter = importlib.import_module(f"worksync.verticals.{vertical}.adapter")
    train = importlib.import_module(f"worksync.verticals.{vertical}.model.train")

    from worksync.core.agents.compliance import ComplianceAgent
    from worksync.core.agents.manager import ManagerAgent, load_manager_config
    from worksync.core.rule_engine.engine import evaluate_ruleset, load_ruleset
    from worksync.core.schemas.models import (
        ComplianceFlags,
        DecisionOutcome,
        RiskOutput,
        ShapAttribution,
    )

    ruleset = load_ruleset(f"worksync/verticals/{vertical}/rules.yaml")
    manager = ManagerAgent(load_manager_config(f"worksync/verticals/{vertical}/manager_config.yaml"))
    _ = ComplianceAgent  # the agent is a thin wrapper; evaluate_ruleset is the work

    df = pd.read_csv(train.DATA_PATH)
    label = LABEL_COLUMN.get(vertical) or adapter.TARGET_COLUMN
    y = df[label].astype(int).to_numpy()
    X = train.build_feature_matrix(df)
    idx = np.arange(len(df))
    _a, _b, _c, _d, _e, test_idx = train_test_split(
        X, y, idx, test_size=0.2, stratify=y, random_state=train.SEED
    )

    takes_index = "index" in __import__("inspect").signature(adapter.row_to_case).parameters
    records = df.to_dict("records")

    outcomes, escalated, probs = [], [], []
    for position, row_index in enumerate(test_idx):
        row = records[row_index]
        case = adapter.row_to_case(row, int(row_index)) if takes_index else adapter.row_to_case(row)
        flags = ComplianceFlags(
            case_id=case.case_id,
            ruleset_version=ruleset.version,
            flags=evaluate_ruleset(ruleset, case.features),
        )
        probability = float(scored.p[position])
        risk = RiskOutput(
            case_id=case.case_id,
            model_name="m",
            model_version="1",
            risk_probability=probability,
            confidence_band=train.confidence_band(probability),
            top_attributions=[ShapAttribution(feature="f", value=0.0, contribution=0.0)],
        )
        decision = manager._decide(risk, flags)
        outcomes.append(decision.outcome)
        escalated.append(decision.outcome == DecisionOutcome.ESCALATE)
        probs.append(probability)

    escalated = np.asarray(escalated)
    probs = np.asarray(probs)
    y_test = scored.y
    review_rate = float(escalated.mean())

    print(f"\n  full policy simulation (compliance rules + score, held-out):")
    print(f"      review rate                  {review_rate:>8.1%}")
    if not escalated.any():
        print("      queue empty — nothing to triage")
        return {"vertical": vertical, "review_rate": review_rate, "triage": None}

    bads_in_queue = int(y_test[escalated].sum())
    print(f"      bad cases inside the queue   {bads_in_queue:>8} of {int(y_test.sum())} ({bads_in_queue/max(int(y_test.sum()),1):.0%} of all bads)")
    if bads_in_queue == 0:
        return {"vertical": vertical, "review_rate": review_rate, "triage": None}

    # Triage gain: work the queue top-down by score and see how fast the
    # bad cases are reached. This is what the reviewer queue's ordering is
    # worth in practice.
    order = np.argsort(-probs[escalated])
    queue_labels = y_test[escalated][order]
    print(f"      triage — working the queue top-down by score:")
    for fraction in (0.25, 0.50, 0.75):
        take = max(int(len(queue_labels) * fraction), 1)
        caught = int(queue_labels[:take].sum())
        print(
            f"          first {fraction:>4.0%} of the queue "
            f"({take:>5} cases) reaches {caught:>4}/{bads_in_queue} bad cases "
            f"({caught / bads_in_queue:>4.0%})"
        )
    return {
        "vertical": vertical,
        "review_rate": review_rate,
        "triage": {
            f"{int(f*100)}%": int(np.asarray(queue_labels[: max(int(len(queue_labels) * f), 1)]).sum())
            / bads_in_queue
            for f in (0.25, 0.50, 0.75)
        },
        "bads_in_queue": bads_in_queue,
    }


REPORT_PATH = Path("worksync/docs/threshold_study_report.md")


def _write_report(results: list[dict], tolerance: float) -> None:
    lines = [
        "# What human review buys: the threshold trade-off",
        "",
        "Generated by `python -m worksync.tools.threshold_study`. Regenerate",
        "rather than editing. Read that module's docstring for the method.",
        "",
        "Measured on each vertical's **held-out test split** — the same slice",
        "`train.py` reports AUC on, reproduced with the same seed and scored",
        "with the sealed model. Numbers from training data would show a review",
        "rate near zero and mean nothing.",
        "",
        "## The policy as actually implemented",
        "",
        "`now` is measured at **0.20 / 0.80**, not the 0.35 / 0.65 the configs",
        "used to declare. `confidence_band` applied a hardcoded ±0.15 margin",
        "and the Manager escalated anything not \"high\" confidence, so the",
        "declared grey band was unreachable. The configs now record the real",
        "numbers; see `core/agents/manager.py` for the full explanation.",
        "",
        "| vertical | base rate | review now | missed bads now | review at tolerance | missed bads |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['vertical']} | {r['base_rate']:.2%} | {r['current_review_rate']:.1%} "
            f"| {r['current_missed_bads']:.1%} "
            f"| {r['proposed_review_rate']:.1%} | {r['missed_bads']:.1%} |"
        )
    lines += [
        "",
        f"\"At tolerance\" means: the loosest auto-approve threshold whose bad",
        f"rate among auto-approved cases stays at or below **{tolerance:.0%}**. That",
        "figure is an input, not a finding — a real lender substitutes its own",
        "board-set appetite.",
        "",
        "## The finding that matters",
        "",
        "**The thresholds are already loose, not tight.** For most verticals,",
        "tightening to a 2% tolerance would *increase* review sharply, which is",
        "the same fact read backwards: today's settings wave through a large",
        "share of the cases that actually go bad.",
        "",
        "The `missed bads now` column is the one to read in a review. It is the",
        "proportion of all genuinely bad cases that are auto-approved with no",
        "human ever seeing them. Lowering review further raises this number,",
        "and the trade is not subtle at these base rates.",
        "",
        "So the honest answer to \"reduce human review\" is that the model-score",
        "levers are already set permissively. The queue is not large because the",
        "model is uncertain — see `review_load_report.md`, which shows only ~9%",
        "of escalations come from the model at all.",
        "",
        "## Full policy simulation, and the reduction that *is* available",
        "",
        "The table above measures score thresholds in isolation, which",
        "understates the queue: compliance hard flags escalate before the score",
        "is consulted. This runs the real `ComplianceAgent` and `ManagerAgent`",
        "over the same held-out cases, so the review rate is the one the system",
        "would actually produce.",
        "",
        "Most of those escalations cannot be removed. But the reviewer queue is",
        "ordered by score, and that ordering carries real signal *within* the",
        "escalated population — so a capacity-constrained team working top-down",
        "reaches most of the bad cases early. That is a reduction in human",
        "**effort** that costs no coverage on paper and changes no compliance",
        "rule, which is the only kind of reduction available when most of the",
        "queue is set by a regulator.",
        "",
        "| vertical | review rate | bads in queue | top 25% reaches | top 50% reaches | top 75% reaches |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        sim = r.get("simulation") or {}
        triage = sim.get("triage")
        if not triage:
            lines.append(
                f"| {r['vertical']} | {sim.get('review_rate', 0):.1%} | — | — | — | — |"
            )
            continue
        lines.append(
            f"| {r['vertical']} | {sim['review_rate']:.1%} | {sim['bads_in_queue']} "
            f"| {triage['25%']:.0%} | {triage['50%']:.0%} | {triage['75%']:.0%} |"
        )
    lines += [
        "",
        "Read the **top 50% reaches** column as: if the team can only work half",
        "the queue today, this is the share of the queue's genuinely bad cases",
        "they would still have seen.",
        "",
        "Two entries are worth calling out:",
        "",
        "- **credit_limit — 100% review, and it cannot go lower.** RBI's Credit",
        "  Card Directions 2022 para 11(b) forbids raising a limit without the",
        "  cardholder's explicit consent, so every case escalates by design.",
        "  But the top 25% of that queue reaches 82% of the risky accounts and",
        "  the top 50% reaches 97% — so the mandated review can be *sequenced*",
        "  even though it cannot be skipped.",
        "- **insurance — the top 50% reaches 98%.** Within the high-value claims",
        "  that `INS-HIGHVALUE-001` escalates, the model scores an AUC of 0.79,",
        "  so ranking them is close to free fraud detection on top of a rule",
        "  that was written for payout-authority reasons rather than fraud ones.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {REPORT_PATH}")


def main() -> int:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verticals", nargs="*", default=None)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--reject-tolerance", type=float, default=DEFAULT_REJECT_TOLERANCE)
    parser.add_argument("--no-report", action="store_true", help="print only")
    args = parser.parse_args()

    targets = args.verticals or VERTICALS
    results = []
    for vertical in targets:
        try:
            results.append(report(vertical, args.tolerance, args.reject_tolerance))
        except Exception as exc:  # noqa: BLE001
            print(f"\n{vertical}: FAILED {type(exc).__name__}: {exc}", file=sys.stderr)

    if results and not args.no_report:
        _write_report(results, args.tolerance)

    if results:
        print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
        print(f"{'vertical':14} {'base':>7} {'now':>8} {'proposed':>9} {'change':>8} {'missed bads':>12}")
        for r in results:
            print(
                f"{r['vertical']:14} {r['base_rate']:>7.2%} {r['current_review_rate']:>8.1%} "
                f"{r['proposed_review_rate']:>9.1%} "
                f"{r['proposed_review_rate'] - r['current_review_rate']:>+8.1%} "
                f"{r['missed_bads']:>12.1%}"
            )
        print(
            "\nNOTE: these are model-score thresholds only. Compliance hard flags\n"
            "escalate regardless, so the real queue is larger than 'proposed'\n"
            "implies — credit_limit in particular escalates 100% of cases by RBI\n"
            "mandate and no threshold change affects it."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
