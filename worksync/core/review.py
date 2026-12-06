"""The reviewer queue: where escalated cases actually go.

## Why this exists

Every control in this system ends the same way — "escalate to a human".
The Manager escalates on a hard compliance flag, on low confidence, on a
grey-band score, and (since Phase 7) on an input the model cannot vouch
for. Until this module, *none of those escalations went anywhere.* The
decision was logged and the case stopped. A control whose output nobody
acts on is a control in name only, and it was the largest gap in the
project.

## The design decision that matters: the queue is derived, not stored

There is no queue table, no status column, no separate state file. The
pending queue is computed from the audit log every time it is asked for.

That is deliberate and it is the whole architecture. A stored queue is a
second source of truth about what happened to a case, and second sources
of truth drift: a crash between "write the review" and "update the queue"
leaves them disagreeing, and then the audit log — the thing the project
stakes its regulatory claim on — is no longer the authoritative record.
Deriving the queue makes that class of bug unrepresentable. The log says a
case was escalated and never reviewed, therefore it is pending. Nothing
else can say otherwise.

The cost is honest and worth stating: `pending()` re-reads the whole log,
so it is O(entries) per call rather than O(1). At this project's scale
(thousands of entries) that is microseconds and the trade is obviously
right. At millions it would need an index — but the index would be a
cache rebuildable from the log, not a second source of truth.

## Reviews are appended, never mutations

A review does not edit the Manager's decision. It appends a new
hash-chained entry recording that a named human looked at a specific
machine decision and decided something else. The original decision stays
in the log exactly as it was.

This matters for the obvious regulatory reason — you cannot rewrite
history in an append-only log — and for a subtler one: "the model said
approve and a human overrode it to reject" is a different and much more
useful fact than "the decision is reject". Overrides are the signal that
tells you a model is drifting, a threshold is wrong, or a rule is
misfiring. Storing only the final answer throws that away.

## Re-runs re-open a case

Case ids come from the source data (`SK_ID_CURR`), so re-running a sample
logs the same `case_id` again. A review therefore applies to *the Manager
decision it followed*, not to the case id in general: if a case is scored
again and escalates again, it returns to the queue. That is the correct
behaviour — the new escalation may rest on a different model version, a
different ruleset, or different inputs, and a human's sign-off on last
week's evidence is not sign-off on this week's.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from worksync.core.agents.audit import AuditLog
from worksync.core.schemas.models import (
    SCHEMA_VERSION,
    AgentName,
    AuditEntry,
    DecisionOutcome,
    Vertical,
)

#: A review with no stated reason is not a review. Short enough not to be
#: busywork, long enough that "ok" and "." do not pass — the point is to
#: make the absence of a justification impossible rather than to police
#: prose quality, which no length check can do.
MIN_RATIONALE_CHARS = 15

#: Overriding a hard compliance flag is the most consequential thing a
#: reviewer can do, so it carries a higher bar. Still only a floor, and
#: still not a substitute for a second approver — see `ReviewQueue.record`.
MIN_OVERRIDE_RATIONALE_CHARS = 40


# The reviewer's verdict reuses DecisionOutcome rather than defining a
# parallel enum, so "approve" from a human and "approve" from the Manager
# are the same value downstream and nothing has to translate between two
# vocabularies. ESCALATE is excluded by a validator: escalating an
# escalation would leave the case in the queue forever with no record of
# why, which is indistinguishable from not having reviewed it.
REVIEWABLE_OUTCOMES = (DecisionOutcome.APPROVE, DecisionOutcome.REJECT)


class ReviewDecision(BaseModel):
    """A human's verdict on one escalated case.

    Deliberately self-contained: it records what the machine decided as
    well as what the human decided. The preceding entries are in the same
    hash chain and could be looked up, but carrying the original decision
    here means a review can be read, displayed and exported on its own, and
    makes "what did this person actually see when they signed off?" a
    question the record answers directly.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    case_id: str
    vertical: Vertical
    outcome: DecisionOutcome
    rationale: str
    #: Free text, and therefore an *attestation* rather than an
    #: authenticated identity: the app has no login, so this records who
    #: someone says they are. Named honestly for that reason. Real
    #: separation of duties needs authentication, which is out of scope.
    reviewed_by: str
    reviewed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    #: What the machine decided, captured at review time.
    original_outcome: DecisionOutcome
    original_reason_codes: list[str] = Field(default_factory=list)
    #: Hard compliance flags that were live when the human approved anyway.
    #: Empty for a rejection or for an escalation that carried no hard flag.
    #: Listed explicitly rather than inferred later, so an override is a
    #: positive assertion in the record and not something a reader has to
    #: reconstruct by joining entries.
    overrode_hard_flags: list[str] = Field(default_factory=list)

    @field_validator("outcome")
    @classmethod
    def _must_be_a_verdict(cls, value: DecisionOutcome) -> DecisionOutcome:
        if value not in REVIEWABLE_OUTCOMES:
            raise ValueError(
                f"a review must approve or reject, not {value.value!r}: "
                f"re-escalating leaves the case pending with no record of why"
            )
        return value

    @field_validator("reviewed_by")
    @classmethod
    def _must_name_someone(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reviewed_by is required: an anonymous sign-off is not a sign-off")
        return value.strip()

    @field_validator("rationale")
    @classmethod
    def _must_be_justified(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < MIN_RATIONALE_CHARS:
            raise ValueError(
                f"rationale must be at least {MIN_RATIONALE_CHARS} characters "
                f"(got {len(cleaned)}): the reason a case was overridden is the "
                f"only part of this record a regulator cannot reconstruct"
            )
        return cleaned

    def model_post_init(self, _context: Any) -> None:
        if self.overrode_hard_flags and len(self.rationale) < MIN_OVERRIDE_RATIONALE_CHARS:
            raise ValueError(
                f"approving over hard flag(s) {', '.join(self.overrode_hard_flags)} "
                f"requires at least {MIN_OVERRIDE_RATIONALE_CHARS} characters of "
                f"justification (got {len(self.rationale)})"
            )

    @property
    def is_override(self) -> bool:
        """True when the human reached a different verdict than the machine.

        An escalation is not itself a verdict, so a review of an escalated
        case is only an *override* if the Manager had actually decided
        something. In this system the Manager escalates rather than
        deciding, so this is normally False — it exists for the case where
        a review is recorded against an auto-approve or auto-reject, which
        the queue does not currently surface but the log can hold.
        """
        return (
            self.original_outcome != DecisionOutcome.ESCALATE
            and self.outcome != self.original_outcome
        )


class PendingReview(BaseModel):
    """One escalated case awaiting a human, assembled from the audit log."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    vertical: Vertical
    escalated_at: datetime
    reason_codes: list[str] = Field(default_factory=list)
    hard_flags: list[str] = Field(default_factory=list)
    risk_probability: float | None = None
    confidence_band: str | None = None
    #: From the Phase 7 input guard. Present means the model was asked to
    #: score values outside its training range, so the reviewer should treat
    #: `risk_probability` as an extrapolation rather than a prediction.
    input_findings: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def has_hard_flag(self) -> bool:
        return bool(self.hard_flags)

    @property
    def input_untrusted(self) -> bool:
        return bool(self.input_findings)


class ReviewQueue:
    """Pending escalations and recorded reviews for one audit log.

    Vertical-agnostic, like every other core component: it is handed an
    `AuditLog` and never learns what vertical it is serving. A queue
    spanning several verticals is several of these, merged by the caller —
    see `worksync.app.pipeline.pending_across_verticals`.
    """

    def __init__(self, audit: AuditLog):
        self.audit = audit

    # ---------------------------------------------------------- reading

    def _walk(self) -> tuple[dict[str, AuditEntry], dict[str, AuditEntry], set[str]]:
        """Single pass over the log, in append order.

        Returns the latest Manager entry per case, the latest Analyst entry
        per case, and the set of cases whose latest Manager decision has
        already been reviewed.

        The ordering logic is the subtle part. A review counts only if it
        appears *after* the Manager entry it is answering, so re-scoring a
        case clears its reviewed status and returns it to the queue. Tracking
        "has a reviewer entry for this case id" instead would mean one
        sign-off silenced every future escalation of the same applicant.
        """
        latest_manager: dict[str, AuditEntry] = {}
        latest_analyst: dict[str, AuditEntry] = {}
        reviewed: set[str] = set()

        for entry in self.audit.read_all():
            if entry.agent == AgentName.MANAGER:
                latest_manager[entry.case_id] = entry
                reviewed.discard(entry.case_id)  # a new decision needs a new review
            elif entry.agent == AgentName.ANALYST:
                latest_analyst[entry.case_id] = entry
            elif entry.agent == AgentName.REVIEWER:
                reviewed.add(entry.case_id)

        return latest_manager, latest_analyst, reviewed

    def pending(self) -> list[PendingReview]:
        """Escalated cases with no review of their current decision.

        Ordered highest risk first. That matches the project's stated intent
        (the credit-limit vertical's score exists precisely to rank this
        queue), but note the trade: strict risk ordering can starve
        low-scoring cases indefinitely. A real deployment needs an age-based
        tiebreak or an SLA; the app offers oldest-first as an alternative so
        the behaviour is at least visible rather than assumed.
        """
        latest_manager, latest_analyst, reviewed = self._walk()

        items: list[PendingReview] = []
        for case_id, entry in latest_manager.items():
            output = entry.payload.get("output", {})
            if output.get("outcome") != DecisionOutcome.ESCALATE.value:
                continue
            if case_id in reviewed:
                continue

            analyst_output = (latest_analyst.get(case_id).payload.get("output", {})
                              if case_id in latest_analyst else {})
            items.append(
                PendingReview(
                    case_id=case_id,
                    vertical=entry.vertical,
                    escalated_at=entry.timestamp,
                    reason_codes=list(output.get("reason_codes") or []),
                    hard_flags=list(output.get("hard_flags") or []),
                    risk_probability=output.get("risk_probability"),
                    confidence_band=output.get("confidence_band"),
                    input_findings=list(analyst_output.get("input_findings") or []),
                )
            )

        items.sort(key=lambda p: (-(p.risk_probability or 0.0), p.escalated_at))
        return items

    def reviews(self) -> list[ReviewDecision]:
        """Every review recorded in this log, oldest first."""
        return [
            ReviewDecision.model_validate(entry.payload["review"])
            for entry in self.audit.read_all()
            if entry.agent == AgentName.REVIEWER
        ]

    def review_for(self, case_id: str) -> ReviewDecision | None:
        """The most recent review of `case_id`, or None."""
        found = [r for r in self.reviews() if r.case_id == case_id]
        return found[-1] if found else None

    # ---------------------------------------------------------- writing

    def record(
        self,
        case_id: str,
        outcome: DecisionOutcome,
        rationale: str,
        reviewed_by: str,
        timestamp: datetime | None = None,
    ) -> ReviewDecision:
        """Append a review of `case_id` to the audit log.

        The original decision, its reason codes and any hard flags are read
        from the log rather than taken from the caller, so a reviewer cannot
        — accidentally or otherwise — record a review against a decision
        that was never made.

        Note what this does *not* do: it does not refuse to approve over a
        hard compliance flag. Humans clearing false positives is the reason
        escalation exists, and a system that made the override impossible
        would simply be worked around outside the audit trail, which is
        strictly worse. What it does instead is make the override
        undeniable — recorded as an explicit list, held to a higher
        justification bar, and surfaced prominently wherever reviews are
        displayed. Making specific rules non-overridable would be a
        reasonable extension (an `overridable: false` field on `RuleDef`)
        and is deliberately not assumed here.
        """
        latest_manager, _analyst, reviewed = self._walk()
        entry = latest_manager.get(case_id)
        if entry is None:
            raise KeyError(f"{case_id} has no logged Manager decision to review")

        output = entry.payload.get("output", {})
        original_outcome = DecisionOutcome(output.get("outcome"))
        if original_outcome != DecisionOutcome.ESCALATE:
            raise ValueError(
                f"{case_id} was auto-{original_outcome.value}d, not escalated; "
                f"only escalated cases are open for review"
            )
        if case_id in reviewed:
            raise ValueError(f"{case_id} has already been reviewed since its last decision")

        hard_flags = list(output.get("hard_flags") or [])
        try:
            decision = self._build(
                entry=entry,
                output=output,
                case_id=case_id,
                outcome=outcome,
                rationale=rationale,
                reviewed_by=reviewed_by,
                timestamp=timestamp,
                hard_flags=hard_flags,
            )
        except ValidationError as exc:
            # Re-raised as a plain ValueError carrying just the human-readable
            # messages. Callers get one exception type for "you did it wrong"
            # instead of having to know pydantic, and the UI can show the text
            # directly — a raw ValidationError buries the actual reason under
            # a type name, a location tuple and a docs URL, which is precisely
            # the message a reviewer needs to read.
            raise ValueError("; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())) from exc

        self.audit.log(
            case_id,
            entry.vertical,
            AgentName.REVIEWER,
            {"review": decision.model_dump(mode="json")},
            timestamp=decision.reviewed_at,
        )
        return decision

    @staticmethod
    def _build(
        *,
        entry: AuditEntry,
        output: dict[str, Any],
        case_id: str,
        outcome: DecisionOutcome,
        rationale: str,
        reviewed_by: str,
        timestamp: datetime | None,
        hard_flags: list[str],
    ) -> ReviewDecision:
        return ReviewDecision(
            case_id=case_id,
            vertical=entry.vertical,
            outcome=outcome,
            rationale=rationale,
            reviewed_by=reviewed_by,
            reviewed_at=timestamp or datetime.now(timezone.utc),
            original_outcome=DecisionOutcome(output.get("outcome")),
            original_reason_codes=list(output.get("reason_codes") or []),
            # Only an approval overrides a hard flag. Rejecting a
            # hard-flagged case agrees with the flag.
            overrode_hard_flags=hard_flags if outcome == DecisionOutcome.APPROVE else [],
        )
