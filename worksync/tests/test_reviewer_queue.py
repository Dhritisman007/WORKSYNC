"""Tests for the reviewer queue (`core.review`).

The queue is derived from the audit log rather than stored, so most of what
is worth testing is about that derivation staying correct under the awkward
cases: re-scored cases, repeated case ids, reviews that arrive out of order,
and the governance rules that make a recorded review mean something.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from worksync.core.agents.audit import AuditLog
from worksync.core.review import (
    MIN_OVERRIDE_RATIONALE_CHARS,
    MIN_RATIONALE_CHARS,
    PendingReview,
    ReviewDecision,
    ReviewQueue,
)
from worksync.core.schemas.models import AgentName, DecisionOutcome, Vertical

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


def _log(tmp_path) -> AuditLog:
    return AuditLog(tmp_path / "audit.jsonl")


def _decide(
    log: AuditLog,
    case_id: str,
    outcome: str,
    *,
    at: datetime = T0,
    reason_codes: list[str] | None = None,
    hard_flags: list[str] | None = None,
    risk: float = 0.5,
    band: str = "low",
) -> None:
    """Append a Manager decision, shaped exactly as the Orchestrator writes it."""
    log.log(
        case_id,
        Vertical.LOAN,
        AgentName.MANAGER,
        {
            "input": {},
            "output": {
                "case_id": case_id,
                "outcome": outcome,
                "reason_codes": reason_codes or [],
                "hard_flags": hard_flags or [],
                "risk_probability": risk,
                "confidence_band": band,
            },
        },
        timestamp=at,
    )


def _score(log: AuditLog, case_id: str, *, at: datetime = T0, findings=None) -> None:
    log.log(
        case_id,
        Vertical.LOAN,
        AgentName.ANALYST,
        {"input": {}, "output": {"input_findings": findings or []}},
        timestamp=at,
    )


# ------------------------------------------------------------ derivation


def test_only_escalated_cases_are_pending(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "approve")
    _decide(log, "loan-2", "reject")
    _decide(log, "loan-3", "escalate")

    assert [p.case_id for p in ReviewQueue(log).pending()] == ["loan-3"]


def test_pending_carries_the_reason_the_manager_escalated(tmp_path):
    log = _log(tmp_path)
    _decide(
        log,
        "loan-1",
        "escalate",
        reason_codes=["HARD_FLAG:KYC-PEP-001", "SOFT_FLAG:X"],
        hard_flags=["KYC-PEP-001"],
        risk=0.42,
        band="high",
    )
    item = ReviewQueue(log).pending()[0]
    assert item.hard_flags == ["KYC-PEP-001"]
    assert item.has_hard_flag
    assert item.risk_probability == 0.42
    assert item.confidence_band == "high"


def test_pending_surfaces_input_guard_findings_from_the_analyst_entry(tmp_path):
    """The reviewer has to know the score is an extrapolation.

    The findings live on the Analyst's output, not the Manager's, so the
    queue has to join the two — and if that join breaks, the queue silently
    stops warning about exactly the cases that most need a human.
    """
    log = _log(tmp_path)
    _score(log, "loan-1", findings=[{"feature": "income_total", "kind": "above_range", "detail": "…"}])
    _decide(log, "loan-1", "escalate", band="unreliable_input")

    item = ReviewQueue(log).pending()[0]
    assert item.input_untrusted
    assert item.input_findings[0]["feature"] == "income_total"


def test_a_reviewed_case_leaves_the_queue(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate")
    queue = ReviewQueue(log)
    assert len(queue.pending()) == 1

    queue.record("loan-1", DecisionOutcome.APPROVE, "Checked the documents and they are in order.", "A. Reviewer")
    assert queue.pending() == []


def test_rescoring_an_escalated_case_returns_it_to_the_queue(tmp_path):
    """Case ids come from the source data, so re-running a sample re-logs
    the same id. A sign-off on last week's evidence is not a sign-off on a
    fresh decision that may rest on a different model or different inputs.
    """
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", at=T0)
    queue = ReviewQueue(log)
    queue.record("loan-1", DecisionOutcome.APPROVE, "Verified income against payslips.", "A. Reviewer")
    assert queue.pending() == []

    _decide(log, "loan-1", "escalate", at=T0 + timedelta(days=7))
    assert [p.case_id for p in queue.pending()] == ["loan-1"]


def test_rescoring_to_an_auto_decision_also_clears_the_queue(tmp_path):
    # The latest Manager decision wins. A case that escalated and then,
    # re-scored, auto-approved is no longer awaiting anybody.
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", at=T0)
    _decide(log, "loan-1", "approve", at=T0 + timedelta(hours=1))
    assert ReviewQueue(log).pending() == []


def test_queue_is_ordered_by_risk_descending(tmp_path):
    log = _log(tmp_path)
    for case_id, risk in [("loan-lo", 0.10), ("loan-hi", 0.90), ("loan-mid", 0.50)]:
        _decide(log, case_id, "escalate", risk=risk)
    assert [p.case_id for p in ReviewQueue(log).pending()] == ["loan-hi", "loan-mid", "loan-lo"]


def test_an_empty_log_has_an_empty_queue(tmp_path):
    assert ReviewQueue(_log(tmp_path)).pending() == []


# ------------------------------------------------------- recording rules


def test_recording_appends_and_leaves_the_original_decision_intact(tmp_path):
    """A review is a new entry, not an edit.

    "The model said escalate and a human approved" is a materially more
    useful fact than "the outcome is approve" — overrides are the signal
    that a threshold is wrong or a rule is misfiring. Mutating the decision
    would throw that away, and would not be append-only.
    """
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", reason_codes=["LOW_CONFIDENCE"])
    ReviewQueue(log).record(
        "loan-1", DecisionOutcome.REJECT, "Stated employer could not be verified.", "A. Reviewer"
    )

    entries = log.entries_for_case("loan-1")
    manager = [e for e in entries if e.agent == AgentName.MANAGER]
    reviewer = [e for e in entries if e.agent == AgentName.REVIEWER]
    assert len(manager) == 1 and len(reviewer) == 1
    assert manager[0].payload["output"]["outcome"] == "escalate"  # unchanged
    assert reviewer[0].payload["review"]["outcome"] == "reject"


def test_the_review_is_inside_the_hash_chain(tmp_path):
    # The whole point of appending to the audit log rather than a side table.
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate")
    ReviewQueue(log).record("loan-1", DecisionOutcome.APPROVE, "Documents verified at branch.", "A. Reviewer")

    ok, bad = log.verify_chain()
    assert ok is True and bad is None


def test_the_review_records_what_the_machine_had_decided(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", reason_codes=["GREY_BAND_SCORE"])
    decision = ReviewQueue(log).record(
        "loan-1", DecisionOutcome.APPROVE, "Score sits just inside the grey band; affordability is fine.", "A. Reviewer"
    )
    assert decision.original_outcome == DecisionOutcome.ESCALATE
    assert decision.original_reason_codes == ["GREY_BAND_SCORE"]


def test_an_unknown_case_cannot_be_reviewed(tmp_path):
    with pytest.raises(KeyError):
        ReviewQueue(_log(tmp_path)).record(
            "loan-nope", DecisionOutcome.APPROVE, "Nothing wrong with this one.", "A. Reviewer"
        )


def test_an_auto_decided_case_cannot_be_reviewed(tmp_path):
    # Only escalations are open for review; silently accepting a review of an
    # auto-approval would let anyone append a "decision" to any case.
    log = _log(tmp_path)
    _decide(log, "loan-1", "approve")
    with pytest.raises(ValueError, match="not escalated"):
        ReviewQueue(log).record(
            "loan-1", DecisionOutcome.REJECT, "I disagree with this approval entirely.", "A. Reviewer"
        )


def test_a_case_cannot_be_reviewed_twice(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate")
    queue = ReviewQueue(log)
    queue.record("loan-1", DecisionOutcome.APPROVE, "Verified against the submitted documents.", "First")
    with pytest.raises(ValueError, match="already been reviewed"):
        queue.record("loan-1", DecisionOutcome.REJECT, "Actually I disagree with the first reviewer.", "Second")


def test_review_must_be_a_verdict_not_another_escalation(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate")
    with pytest.raises(ValueError, match="approve or reject"):
        ReviewQueue(log).record(
            "loan-1", DecisionOutcome.ESCALATE, "I would like someone else to look at this.", "A. Reviewer"
        )


def test_review_requires_a_named_reviewer(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate")
    with pytest.raises(ValueError, match="anonymous"):
        ReviewQueue(log).record("loan-1", DecisionOutcome.APPROVE, "Everything checks out here.", "   ")


def test_review_requires_a_rationale(tmp_path):
    """The rationale is the only part of the record that cannot be
    reconstructed from the data afterwards."""
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate")
    with pytest.raises(ValueError, match=f"at least {MIN_RATIONALE_CHARS}"):
        ReviewQueue(log).record("loan-1", DecisionOutcome.APPROVE, "ok", "A. Reviewer")


# ------------------------------------------------------ hard-flag override


def test_approving_over_a_hard_flag_is_recorded_as_an_override(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", hard_flags=["KYC-PEP-001", "KYC-SANCTION-001"])
    decision = ReviewQueue(log).record(
        "loan-1",
        DecisionOutcome.APPROVE,
        "PEP match is a homonym: date of birth and nationality both differ from the listed individual.",
        "A. Reviewer",
    )
    assert decision.overrode_hard_flags == ["KYC-PEP-001", "KYC-SANCTION-001"]


def test_approving_over_a_hard_flag_demands_a_fuller_justification(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", hard_flags=["KYC-PEP-001"])
    with pytest.raises(ValueError, match=f"at least {MIN_OVERRIDE_RATIONALE_CHARS}"):
        # Long enough for an ordinary review, not for an override.
        ReviewQueue(log).record(
            "loan-1", DecisionOutcome.APPROVE, "Checked, seems fine", "A. Reviewer"
        )


def test_rejecting_a_hard_flagged_case_is_not_an_override(tmp_path):
    # Rejecting agrees with the flag, so it carries neither the override
    # record nor the higher justification bar.
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", hard_flags=["KYC-PEP-001"])
    decision = ReviewQueue(log).record(
        "loan-1", DecisionOutcome.REJECT, "Sanctions match confirmed.", "A. Reviewer"
    )
    assert decision.overrode_hard_flags == []


def test_overriding_cannot_be_hidden_by_lying_about_the_flags(tmp_path):
    """Hard flags come from the log, never from the caller.

    If a reviewer could pass their own flag list, an override would be
    recordable as an ordinary approval and the higher bar would be optional.
    """
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", hard_flags=["INS-HIGHVALUE-001"])
    decision = ReviewQueue(log).record(
        "loan-1",
        DecisionOutcome.APPROVE,
        "Loss adjuster attended on site and confirmed the claimed value is accurate.",
        "A. Reviewer",
    )
    assert decision.overrode_hard_flags == ["INS-HIGHVALUE-001"]


# -------------------------------------------------------------- read-back


def test_reviews_are_readable_back_out_of_the_log(tmp_path):
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate")
    _decide(log, "loan-2", "escalate")
    queue = ReviewQueue(log)
    queue.record("loan-1", DecisionOutcome.APPROVE, "Affordability confirmed from payslips.", "First")
    queue.record("loan-2", DecisionOutcome.REJECT, "Address could not be verified at all.", "Second")

    reviews = queue.reviews()
    assert [r.case_id for r in reviews] == ["loan-1", "loan-2"]
    assert queue.review_for("loan-2").reviewed_by == "Second"
    assert queue.review_for("loan-nope") is None


def test_rationale_whitespace_is_normalised_not_counted_as_length(tmp_path):
    # Otherwise "a" plus twenty spaces satisfies the minimum.
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate")
    with pytest.raises(ValueError, match=f"at least {MIN_RATIONALE_CHARS}"):
        ReviewQueue(log).record("loan-1", DecisionOutcome.APPROVE, "ok" + " " * 40, "A. Reviewer")


def test_review_decision_round_trips_through_json(tmp_path):
    # It is persisted as JSON inside an audit payload, so this is the real
    # storage path, not a formality.
    log = _log(tmp_path)
    _decide(log, "loan-1", "escalate", hard_flags=["X-001"])
    original = ReviewQueue(log).record(
        "loan-1",
        DecisionOutcome.APPROVE,
        "Verified with the counterparty directly and the exposure is acceptable.",
        "A. Reviewer",
    )
    restored = ReviewDecision.model_validate_json(original.model_dump_json())
    assert restored == original


# ----------------------------------------------------------- integration


def test_queue_works_against_a_real_orchestrator_run(tmp_path):
    """End to end on the actual pipeline, not hand-written log entries.

    The queue reads a payload shape produced by the Orchestrator; building
    that shape by hand in every other test here means nothing checks that
    the two still agree.
    """
    from worksync.core.agents.analyst import AnalystAgent
    from worksync.core.agents.compliance import ComplianceAgent
    from worksync.core.agents.manager import ManagerAgent, load_manager_config
    from worksync.core.orchestrator import Orchestrator
    from worksync.core.rule_engine.engine import load_ruleset
    from worksync.core.schemas.models import CaseRecord, RiskOutput, ShapAttribution

    class _AlwaysUncertain:
        """Scores mid-range with low confidence, so the Manager escalates."""

        def predict(self, case: CaseRecord) -> RiskOutput:
            return RiskOutput(
                case_id=case.case_id,
                model_name="stub",
                model_version="0.0.0",
                risk_probability=0.5,
                confidence_band="low",
                top_attributions=[ShapAttribution(feature="f", value=1.0, contribution=0.1)],
            )

    audit = AuditLog(tmp_path / "audit.jsonl")
    orchestrator = Orchestrator(
        analyst=AnalystAgent(_AlwaysUncertain()),
        compliance=ComplianceAgent(load_ruleset("worksync/verticals/loan/rules.yaml")),
        manager=ManagerAgent(load_manager_config("worksync/verticals/loan/manager_config.yaml")),
        audit=audit,
        model_version="stub-0.0.0",
    )
    decision = orchestrator.run_case(
        CaseRecord(
            case_id="loan-e2e-1",
            vertical=Vertical.LOAN,
            entity_id="e1",
            features={"income_total": 100000},
        )
    )
    assert decision.outcome == DecisionOutcome.ESCALATE

    queue = ReviewQueue(audit)
    pending = queue.pending()
    assert [p.case_id for p in pending] == ["loan-e2e-1"]
    assert isinstance(pending[0], PendingReview)

    queue.record(
        "loan-e2e-1", DecisionOutcome.APPROVE, "Manually underwritten; affordability confirmed.", "A. Reviewer"
    )
    assert queue.pending() == []
    ok, bad = audit.verify_chain()
    assert ok is True and bad is None
