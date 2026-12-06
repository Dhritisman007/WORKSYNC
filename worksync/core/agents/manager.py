"""The Manager Agent: implements bounded authority (docs/manager_authority.md).

Precedence, fixed here and not configurable per vertical:
  1. A triggered hard compliance flag always wins (reject or escalate, per
     that rule's own `action` — never auto-approved through).
  2. Otherwise, a confidence band the vertical marks as escalating (in
     practice `unreliable_input`, set by the out-of-distribution guard)
     always escalates.
  3. Otherwise, a score inside the grey band escalates.
  4. Otherwise (trustworthy input, outside grey band, no hard flag), the
     score side of the grey band decides approve vs reject.
  A triggered soft flag never blocks an auto-decision by itself unless the
  vertical config says so (`escalate_on_soft_flag`); either way it is always
  recorded in `reason_codes`.

Only the thresholds below are per-vertical config; the precedence order is
fixed in code so it is provably identical across verticals.

## Why step 2 is about *coverage*, not risk level

Steps 2 and 3 used to be the same test written twice, and the duplication
made step 3 unreachable.

`confidence_band` is a function of the probability — it reports how far the
score sits from the grey band. The config then listed which bands counted
as confident (`high` only), so with a grey band of 0.35/0.65 and the
band function's hardcoded +/-0.15 margin, "not high confidence" meant
`0.20 < p < 0.80`. Any score inside the configured grey band had already
failed step 2, so **step 3 could never fire and `GREY_BAND_SCORE` was
unreachable** — the real auto-decision boundary was 0.20/0.80, not the
0.35/0.65 the config declared and the UI displayed. Changing the configured
grey band did nothing at all.

The split now is between two genuinely different questions:

  - **Grey band (step 3) — risk.** The score is real and trustworthy, and
    it sits in the middle. A human decides. Thresholds are per-vertical
    config, set from measured outcomes (`tools/threshold_study.py`).
  - **Confidence (step 2) — coverage.** We cannot vouch for the score at
    all, because the input was outside anything the model was trained on.
    Nothing about the number is informative, so no threshold applies.

Hence `escalate_on_confidence_bands` rather than the old
`high_confidence_bands`: the config now names the bands that *stop* an
auto-decision, which is both the shorter list and the honest description of
what the field does. `confidence_band` is still reported and still useful
to a reader as "how close to the boundary was this", but it no longer
secretly overrides the thresholds.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from worksync.core.agents.base_agent import BaseAgent
from worksync.core.schemas.models import (
    AgentName,
    ComplianceFlags,
    Decision,
    DecisionOutcome,
    Envelope,
    RiskOutput,
    Severity,
)


class ManagerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grey_band_lower: float = Field(ge=0.0, le=1.0)
    grey_band_upper: float = Field(ge=0.0, le=1.0)
    #: Confidence bands that force an escalation regardless of the score.
    #: Normally just ["unreliable_input"] — see the module docstring for why
    #: this replaced `high_confidence_bands`, which expressed the same idea
    #: inverted and made the grey band unreachable.
    escalate_on_confidence_bands: list[str] = Field(default_factory=list)
    escalate_on_soft_flag: bool = False

    @model_validator(mode="after")
    def _grey_band_is_ordered(self) -> ManagerConfig:
        if self.grey_band_lower > self.grey_band_upper:
            raise ValueError(
                f"grey_band_lower ({self.grey_band_lower}) is above "
                f"grey_band_upper ({self.grey_band_upper})"
            )
        return self


def load_manager_config(path: str | Path) -> ManagerConfig:
    data = yaml.safe_load(Path(path).read_text())
    return ManagerConfig.model_validate(data)


class ManagerAgent(BaseAgent):
    name = AgentName.MANAGER

    def __init__(self, config: ManagerConfig):
        self.config = config

    def handle(self, envelope: Envelope) -> Envelope:
        risk = RiskOutput.model_validate(envelope.payload["risk"])
        compliance = ComplianceFlags.model_validate(envelope.payload["compliance"])
        decision = self._decide(risk, compliance)
        return Envelope(
            case_id=risk.case_id,
            vertical=envelope.vertical,
            agent=self.name,
            payload=decision.model_dump(mode="json"),
        )

    def _decide(self, risk: RiskOutput, compliance: ComplianceFlags) -> Decision:
        hard_flags = [
            f for f in compliance.flags if f.severity == Severity.HARD and f.triggered
        ]
        soft_flags = [
            f for f in compliance.flags if f.severity == Severity.SOFT and f.triggered
        ]
        soft_reason_codes = [f"SOFT_FLAG:{f.rule_id}" for f in soft_flags]

        if hard_flags:
            actions = {f.action for f in hard_flags}
            outcome = (
                DecisionOutcome.REJECT if "reject" in actions else DecisionOutcome.ESCALATE
            )
            reason_codes = [f"HARD_FLAG:{f.rule_id}" for f in hard_flags] + soft_reason_codes
            return Decision(
                case_id=risk.case_id,
                outcome=outcome,
                reason_codes=reason_codes,
                risk_probability=risk.risk_probability,
                confidence_band=risk.confidence_band,
                hard_flags=[f.rule_id for f in hard_flags],
            )

        if soft_flags and self.config.escalate_on_soft_flag:
            return Decision(
                case_id=risk.case_id,
                outcome=DecisionOutcome.ESCALATE,
                reason_codes=soft_reason_codes,
                risk_probability=risk.risk_probability,
                confidence_band=risk.confidence_band,
            )

        cannot_vouch = risk.confidence_band in self.config.escalate_on_confidence_bands
        in_grey_band = (
            self.config.grey_band_lower <= risk.risk_probability <= self.config.grey_band_upper
        )

        if cannot_vouch:
            # Reason code names the cause rather than saying "low
            # confidence": the score is not weak, it is uninterpretable,
            # and the reviewer needs to know which of the two they face.
            return Decision(
                case_id=risk.case_id,
                outcome=DecisionOutcome.ESCALATE,
                reason_codes=["UNTRUSTED_INPUT"] + soft_reason_codes,
                risk_probability=risk.risk_probability,
                confidence_band=risk.confidence_band,
            )

        if in_grey_band:
            return Decision(
                case_id=risk.case_id,
                outcome=DecisionOutcome.ESCALATE,
                reason_codes=["GREY_BAND_SCORE"] + soft_reason_codes,
                risk_probability=risk.risk_probability,
                confidence_band=risk.confidence_band,
            )

        outcome = (
            DecisionOutcome.APPROVE
            if risk.risk_probability < self.config.grey_band_lower
            else DecisionOutcome.REJECT
        )
        return Decision(
            case_id=risk.case_id,
            outcome=outcome,
            reason_codes=[f"AUTO_{outcome.value.upper()}"] + soft_reason_codes,
            risk_probability=risk.risk_probability,
            confidence_band=risk.confidence_band,
        )
