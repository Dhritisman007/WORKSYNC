"""Where the reviewer queue actually comes from, and how much of it can move.

    python -m worksync.tools.review_load

## Why this exists

"Make the model good enough that human review drops" assumes the model is
what causes the review. This tool checks that assumption against the audit
log instead of assuming it, and classifies every escalation by what it
would take to remove it:

- **mandated** — a hard rule whose `basis` is `regulation`. Cannot be
  reduced. Reducing it is not a better model, it is a compliance breach.
- **policy** — a hard or soft rule whose `basis` is `internal_policy`. The
  team chose the threshold, so the team can change it. A business decision
  with a measurable cost, not an engineering one.
- **model** — the score landed in the grey band, or the input guard could
  not vouch for it. The only category a better model shrinks.

The distinction matters because the three have completely different
owners. Grouping them under one "escalation rate" invites the fallacy that
retraining will fix a number set by RBI.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from worksync.core.agents.audit import AuditLog
from worksync.core.rule_engine.engine import load_ruleset

AUDIT_DIR = Path("worksync/logs/audit")
REPORT_PATH = Path("worksync/docs/review_load_report.md")

VERTICALS = ["loan", "kyc_aml", "bnpl", "insurance", "collections", "credit_limit"]

MANDATED, POLICY, MODEL = "mandated", "policy", "model"


def rule_basis_index() -> dict[str, tuple[str, str]]:
    """rule_id -> (basis, source_regulation), across every vertical.

    Read from the same `rules.yaml` the Compliance Agent uses, so a rule
    reclassified from internal policy to regulation is reflected here
    without anyone remembering to update this tool.
    """
    index: dict[str, tuple[str, str]] = {}
    for vertical in VERTICALS:
        path = Path(f"worksync/verticals/{vertical}/rules.yaml")
        if not path.exists():
            continue
        for rule in load_ruleset(path).rules:
            index[rule.id] = (rule.basis, rule.source_regulation)
    return index


def classify(reason_codes: list[str], basis: dict[str, tuple[str, str]]) -> tuple[str, str]:
    """Return (category, label) for one escalation.

    Hard flags are checked first because the Manager's precedence puts them
    first: if a hard flag fired, the score was never consulted, so
    attributing the escalation to the model would be wrong even when the
    score also happened to be in the grey band.
    """
    hard = [c.removeprefix("HARD_FLAG:") for c in reason_codes if c.startswith("HARD_FLAG:")]
    if hard:
        # Mandated wins over policy: one regulation-backed flag is enough to
        # make the escalation unavoidable whatever else fired alongside it.
        if any(basis.get(r, ("regulation", ""))[0] == "regulation" for r in hard):
            return MANDATED, f"hard rule (regulation): {', '.join(hard)}"
        return POLICY, f"hard rule (internal policy): {', '.join(hard)}"

    if "UNTRUSTED_INPUT" in reason_codes:
        return MODEL, "input outside training range"
    if "GREY_BAND_SCORE" in reason_codes or "LOW_CONFIDENCE" in reason_codes:
        # LOW_CONFIDENCE is the pre-Phase-9 spelling, kept so historical log
        # entries still classify rather than falling into "other".
        return MODEL, "score in the grey band"

    soft = [c.removeprefix("SOFT_FLAG:") for c in reason_codes if c.startswith("SOFT_FLAG:")]
    if soft:
        if any(basis.get(r, ("internal_policy", ""))[0] == "regulation" for r in soft):
            return MANDATED, f"soft rule (regulation): {', '.join(soft)}"
        return POLICY, f"soft rule (internal policy): {', '.join(soft)}"

    return MODEL, "other"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-report", action="store_true", help="print only")
    args = parser.parse_args()

    basis = rule_basis_index()
    per_vertical: dict[str, dict] = {}
    totals = Counter()
    labels = Counter()
    all_cases = all_escalations = 0

    for vertical in VERTICALS:
        path = AUDIT_DIR / f"{vertical}.jsonl"
        if not path.exists():
            continue
        latest: dict[str, dict] = {}
        for entry in AuditLog(path).read_all():
            if entry.agent.value == "manager":
                latest[entry.case_id] = entry.payload.get("output", {})

        counts = Counter()
        for output in latest.values():
            if output.get("outcome") != "escalate":
                continue
            category, label = classify(list(output.get("reason_codes") or []), basis)
            counts[category] += 1
            labels[label] += 1
        escalations = sum(counts.values())
        per_vertical[vertical] = {"cases": len(latest), "escalations": escalations, "counts": counts}
        totals.update(counts)
        all_cases += len(latest)
        all_escalations += escalations

    print(f"{'vertical':14} {'cases':>6} {'escal':>6} {'rate':>6} {'mandated':>9} {'policy':>7} {'model':>6}")
    print("-" * 64)
    for vertical, data in per_vertical.items():
        c = data["counts"]
        rate = data["escalations"] / data["cases"] if data["cases"] else 0.0
        print(
            f"{vertical:14} {data['cases']:>6} {data['escalations']:>6} {rate:>5.0%} "
            f"{c[MANDATED]:>9} {c[POLICY]:>7} {c[MODEL]:>6}"
        )
    print("-" * 64)
    rate = all_escalations / all_cases if all_cases else 0.0
    print(
        f"{'ALL':14} {all_cases:>6} {all_escalations:>6} {rate:>5.0%} "
        f"{totals[MANDATED]:>9} {totals[POLICY]:>7} {totals[MODEL]:>6}"
    )

    if all_escalations:
        print(f"\nShare of the queue by who can change it:")
        for category, note in [
            (MANDATED, "cannot be reduced — regulation"),
            (POLICY, "business decision, measurable cost"),
            (MODEL, "the only part a better model shrinks"),
        ]:
            print(f"   {category:10} {totals[category]:>4}  {totals[category] / all_escalations:>5.0%}  {note}")

        print("\nMost common causes:")
        for label, count in labels.most_common(6):
            print(f"   {count:>4}  {label}")

    if args.no_report or not all_escalations:
        return 0

    lines = [
        "# Where the reviewer queue comes from",
        "",
        "Generated by `python -m worksync.tools.review_load`, read from the",
        "audit log. Regenerate it rather than editing it.",
        "",
        "Every escalation is classified by **who can change it**, because the",
        "three categories have completely different owners and lumping them",
        "into one \"escalation rate\" invites the fallacy that retraining will",
        "fix a number set by RBI.",
        "",
        f"- **mandated — {totals[MANDATED] / all_escalations:.0%}**: a hard rule whose basis is",
        "  `regulation`. Cannot be reduced; reducing it is a compliance breach.",
        f"- **policy — {totals[POLICY] / all_escalations:.0%}**: an internal-policy rule. The team set the",
        "  threshold, so the team can move it — a business decision with a",
        "  measurable cost, not an engineering one.",
        f"- **model — {totals[MODEL] / all_escalations:.0%}**: the score landed in the grey band, or the",
        "  input guard could not vouch for it. The only part a better model shrinks.",
        "",
        "| vertical | cases | escalated | rate | mandated | policy | model |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for vertical, data in per_vertical.items():
        c = data["counts"]
        r = data["escalations"] / data["cases"] if data["cases"] else 0.0
        lines.append(
            f"| {vertical} | {data['cases']} | {data['escalations']} | {r:.0%} "
            f"| {c[MANDATED]} | {c[POLICY]} | {c[MODEL]} |"
        )
    lines.append(
        f"| **all** | **{all_cases}** | **{all_escalations}** | **{rate:.0%}** "
        f"| **{totals[MANDATED]}** | **{totals[POLICY]}** | **{totals[MODEL]}** |"
    )
    lines += [
        "",
        "## Most common causes",
        "",
        "| count | cause |",
        "|---:|---|",
    ]
    lines += [f"| {count} | {label} |" for label, count in labels.most_common(8)]
    lines += [
        "",
        "## What this means for \"make the model better so review drops\"",
        "",
        f"Model-driven escalations are **{totals[MODEL] / all_escalations:.0%}** of the queue. Even a model that",
        "never needed a human again would leave",
        f"**{1 - totals[MODEL] / all_escalations:.0%}** of the current queue standing, because those cases",
        "are escalated by compliance rules before the score is ever consulted.",
        "",
        "See `threshold_study_report.md` for what moving the model thresholds",
        "would cost in missed bad cases, and `security_model.md` for why the",
        "input guard escalates what it does.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
