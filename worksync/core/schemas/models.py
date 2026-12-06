"""Versioned data contracts shared by every vertical and every agent.

Nothing in this module may import from worksync.verticals.*. Any field that
is specific to one vertical belongs in that vertical's adapter output inside
`CaseRecord.features`, not as a new top-level field here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.1.0"


class Vertical(str, Enum):
    LOAN = "loan"
    KYC_AML = "kyc_aml"
    BNPL = "bnpl"
    INSURANCE = "insurance"
    COLLECTIONS = "collections"
    CREDIT_LIMIT = "credit_limit"
    DUMMY = "dummy"


class AgentName(str, Enum):
    """Who acted, for `AuditEntry.agent` and `Envelope.agent`.

    REVIEWER is a human, not an agent, and never sends or receives an
    Envelope. It lives here because this enum is really the *actor* slot of
    an audit entry, and a human overriding a machine decision is precisely
    the event an audit trail exists to record — putting it in a separate
    field would have meant a second schema version bump and another
    hash-compatibility migration for no gain in meaning.
    """

    INGESTION = "ingestion"
    ANALYST = "analyst"
    COMPLIANCE = "compliance"
    MANAGER = "manager"
    AUDIT = "audit"
    REVIEWER = "reviewer"


class Severity(str, Enum):
    HARD = "hard"
    SOFT = "soft"
    INFO = "info"


class DecisionOutcome(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    ESCALATE = "escalate"


class DocumentRef(BaseModel):
    """Metadata placeholder for a document/image input. OCR is a stretch goal;
    for now the document is represented by metadata only."""

    model_config = ConfigDict(extra="forbid")

    doc_type: str
    verified: bool = False
    reference: str | None = None


class CaseRecord(BaseModel):
    """The versioned contract every vertical adapter must produce.

    Every vertical must fit into this without adding top-level fields.
    Vertical-specific data goes inside `features`.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    case_id: str
    vertical: Vertical
    entity_id: str
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    features: dict[str, Any] = Field(default_factory=dict)
    documents: list[DocumentRef] = Field(default_factory=list)


class ShapAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    value: float
    contribution: float


class RiskOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    case_id: str
    model_name: str
    model_version: str
    risk_probability: float = Field(ge=0.0, le=1.0)
    confidence_band: str
    top_attributions: list[ShapAttribution] = Field(default_factory=list)
    # Why the confidence band may read "unreliable_input": each entry names a
    # feature whose value fell outside what the model was trained on. Carried
    # on the risk output (rather than raised) so the reason reaches both the
    # audit log and the human reviewing the escalation — an escalation whose
    # cause is not recorded is not much better than a silent auto-decision.
    # Kept as plain dicts to avoid core.schemas importing core.input_guard;
    # the shape is core.input_guard.InputFinding.
    input_findings: list[dict[str, Any]] = Field(default_factory=list)


class ComplianceFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    description: str
    source_regulation: str
    severity: Severity
    action: str
    # "regulation" | "internal_policy" — defaulted so audit logs written
    # before this field existed still load.
    basis: str = "regulation"
    verified: bool = False
    triggered: bool = True
    evidence: dict[str, Any] = Field(default_factory=dict)


class ComplianceFlags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    case_id: str
    ruleset_version: str
    flags: list[ComplianceFlag] = Field(default_factory=list)

    @property
    def has_hard_flag(self) -> bool:
        return any(f.severity == Severity.HARD and f.triggered for f in self.flags)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    case_id: str
    outcome: DecisionOutcome
    reason_codes: list[str] = Field(default_factory=list)
    risk_probability: float | None = None
    confidence_band: str | None = None
    hard_flags: list[str] = Field(default_factory=list)


class AuditEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    case_id: str
    vertical: Vertical
    agent: AgentName
    timestamp: datetime
    model_version: str | None = None
    ruleset_version: str | None = None
    # Content digests, added in schema 1.1.0. The *_version fields above are
    # self-reported strings: editing rules.yaml without bumping its `version`
    # leaves the log claiming the old ruleset ran. These two bind the entry to
    # the actual bytes — `ruleset_digest` is sha256 of the rules.yaml file as
    # loaded, `model_digest` is sha256 of the artifact manifest that sealed the
    # model binaries. A decision can therefore be tied to the exact rules and
    # artifacts that produced it, not merely to what they called themselves.
    #
    # Optional because the one place that legitimately has neither is the
    # Manager entry (it consumes the other agents' outputs rather than loading
    # rules or a model), and because schema-1.0.0 entries predate the fields.
    model_digest: str | None = None
    ruleset_digest: str | None = None
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str


class Envelope(BaseModel):
    """The only object agents exchange. Agents never call each other
    directly; only the orchestrator routes envelopes between them."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    case_id: str
    vertical: Vertical
    agent: AgentName
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: dict[str, Any]
