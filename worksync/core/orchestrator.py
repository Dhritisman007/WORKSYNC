"""Runs the fixed pipeline for any vertical: it is handed agent instances and
a CaseRecord, and knows nothing else about the vertical. This is what lets
the same orchestrator run all four BFSI verticals — and the dummy one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from worksync.core.agents.audit import AuditLog
from worksync.core.agents.analyst import AnalystAgent
from worksync.core.agents.compliance import ComplianceAgent
from worksync.core.agents.manager import ManagerAgent
from worksync.core.schemas.models import (
    AgentName,
    CaseRecord,
    ComplianceFlags,
    Decision,
    Envelope,
    RiskOutput,
)


@dataclass
class CaseResult:
    """Everything one case produced — used by the Phase 5 demo app to show
    intermediate steps. `run_case()` only needs the final `decision`, so it
    stays the simple return type for everyone else (tests, run_samples.py)."""

    risk: RiskOutput
    compliance: ComplianceFlags
    decision: Decision


class Orchestrator:
    def __init__(
        self,
        analyst: AnalystAgent,
        compliance: ComplianceAgent,
        manager: ManagerAgent,
        audit: AuditLog,
        model_version: str | None = None,
    ):
        self.analyst = analyst
        self.compliance = compliance
        self.manager = manager
        self.audit = audit
        self.model_version = model_version

    def run_case(self, case: CaseRecord) -> Decision:
        return self.run_case_with_detail(case).decision

    def run_case_with_detail(
        self, case: CaseRecord, on_step: Callable[[str], None] | None = None
    ) -> CaseResult:
        """`on_step`, if given, is called with "ingest", "analyst",
        "compliance" and "manager" right after each stage completes — purely
        a progress hook for a caller (e.g. the demo app) that wants to show
        real pipeline progress. Optional and side-effect-free from the
        pipeline's own point of view; omitting it reproduces the exact
        previous behavior."""
        case_payload = case.model_dump(mode="json")
        if on_step:
            on_step("ingest")

        risk_env = self.analyst.handle(
            Envelope(case_id=case.case_id, vertical=case.vertical, agent=AgentName.ANALYST, payload=case_payload)
        )
        self.audit.log(
            case.case_id,
            case.vertical,
            AgentName.ANALYST,
            {"input": case_payload, "output": risk_env.payload},
            model_version=self.model_version,
            # Read off the risk model rather than passed in by every caller,
            # for the same reason ruleset_version is read off the ruleset
            # below: the object that owns the fact should supply it. `getattr`
            # because RiskModel is a structural protocol — a model that loads
            # nothing from disk (the parity test's stub) has no artifacts to
            # digest, and that is a legitimate absence, not an error.
            model_digest=getattr(self.analyst.model, "artifacts_digest", None),
        )
        if on_step:
            on_step("analyst")

        compliance_env = self.compliance.handle(
            Envelope(case_id=case.case_id, vertical=case.vertical, agent=AgentName.COMPLIANCE, payload=case_payload)
        )
        self.audit.log(
            case.case_id,
            case.vertical,
            AgentName.COMPLIANCE,
            {"input": case_payload, "output": compliance_env.payload},
            ruleset_version=self.compliance.ruleset.version,
            ruleset_digest=self.compliance.ruleset.content_digest or None,
        )
        if on_step:
            on_step("compliance")

        manager_input = {"risk": risk_env.payload, "compliance": compliance_env.payload}
        manager_env = self.manager.handle(
            Envelope(case_id=case.case_id, vertical=case.vertical, agent=AgentName.MANAGER, payload=manager_input)
        )
        self.audit.log(
            case.case_id,
            case.vertical,
            AgentName.MANAGER,
            {"input": manager_input, "output": manager_env.payload},
        )
        if on_step:
            on_step("manager")

        return CaseResult(
            risk=RiskOutput.model_validate(risk_env.payload),
            compliance=ComplianceFlags.model_validate(compliance_env.payload),
            decision=Decision.model_validate(manager_env.payload),
        )
