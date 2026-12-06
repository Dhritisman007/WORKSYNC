from worksync.core.agents.manager import ManagerConfig, ManagerAgent
from worksync.core.schemas.models import (
    AgentName,
    ComplianceFlag,
    ComplianceFlags,
    DecisionOutcome,
    Envelope,
    RiskOutput,
    Severity,
    Vertical,
)

CONFIG = ManagerConfig(
    grey_band_lower=0.4,
    grey_band_upper=0.6,
    escalate_on_confidence_bands=["unreliable_input"],
    escalate_on_soft_flag=False,
)


def _envelope(risk: RiskOutput, flags: ComplianceFlags) -> Envelope:
    return Envelope(
        case_id=risk.case_id,
        vertical=Vertical.DUMMY,
        agent=AgentName.MANAGER,
        payload={"risk": risk.model_dump(mode="json"), "compliance": flags.model_dump(mode="json")},
    )


def _risk(prob: float, band: str = "high") -> RiskOutput:
    return RiskOutput(
        case_id="c1", model_name="dummy", model_version="0.1.0",
        risk_probability=prob, confidence_band=band,
    )


def _flags(*fs: ComplianceFlag) -> ComplianceFlags:
    return ComplianceFlags(case_id="c1", ruleset_version="0.1.0", flags=list(fs))


def test_auto_approve_clearly_good_high_confidence():
    manager = ManagerAgent(CONFIG)
    out = manager.handle(_envelope(_risk(0.1, "high"), _flags()))
    assert out.payload["outcome"] == DecisionOutcome.APPROVE.value


def test_auto_reject_clearly_bad_high_confidence():
    manager = ManagerAgent(CONFIG)
    out = manager.handle(_envelope(_risk(0.9, "high"), _flags()))
    assert out.payload["outcome"] == DecisionOutcome.REJECT.value


def test_grey_band_escalates_even_at_high_confidence():
    manager = ManagerAgent(CONFIG)
    out = manager.handle(_envelope(_risk(0.5, "high"), _flags()))
    assert out.payload["outcome"] == DecisionOutcome.ESCALATE.value
    assert "GREY_BAND_SCORE" in out.payload["reason_codes"]


def test_untrusted_input_escalates_regardless_of_score():
    """A band the config marks as escalating overrides a clear score.

    This is the out-of-distribution guard's hook: the score may look
    decisively safe, but if the input was outside anything the model was
    trained on then the number is an extrapolation and means nothing.
    """
    manager = ManagerAgent(CONFIG)
    out = manager.handle(_envelope(_risk(0.05, "unreliable_input"), _flags()))
    assert out.payload["outcome"] == DecisionOutcome.ESCALATE.value
    assert "UNTRUSTED_INPUT" in out.payload["reason_codes"]


def test_a_band_label_does_not_override_a_score_outside_the_grey_band():
    """The behaviour change that made the grey band work.

    `confidence_band` reports how near the score sits to the boundary, and
    the Manager used to escalate anything not labelled "high". Since that
    label is itself a function of the probability, it duplicated the grey
    band with different numbers — and because its margin was wider, the
    grey band could never fire. A score clearly outside the band is now
    auto-decided whatever the diagnostic label says.
    """
    manager = ManagerAgent(CONFIG)
    out = manager.handle(_envelope(_risk(0.05, "low"), _flags()))
    assert out.payload["outcome"] == DecisionOutcome.APPROVE.value


def test_grey_band_is_reachable_with_the_real_confidence_band_function():
    """Regression test for the dead-code bug, written to catch what the
    other tests in this file structurally could not.

    Every other test here hand-feeds a `confidence_band` string. That is
    why the bug survived: `_risk(0.5, "high")` is a combination the real
    `confidence_band` can never produce, so the suite was exercising a
    state the system could not reach while the reachable state went
    untested. This test derives the band the way production does.
    """
    from worksync.core.agents.manager import load_manager_config
    from worksync.verticals.loan.model.train import confidence_band

    config = load_manager_config("worksync/verticals/loan/manager_config.yaml")
    manager = ManagerAgent(config)
    midpoint = (config.grey_band_lower + config.grey_band_upper) / 2

    out = manager.handle(_envelope(_risk(midpoint, confidence_band(midpoint)), _flags()))
    assert out.payload["outcome"] == DecisionOutcome.ESCALATE.value
    assert "GREY_BAND_SCORE" in out.payload["reason_codes"], (
        "the configured grey band must be reachable; if this fails, the "
        "declared thresholds are being shadowed by something else again"
    )


def test_hard_flag_forces_reject_even_with_clearly_good_score():
    manager = ManagerAgent(CONFIG)
    hard = ComplianceFlag(
        rule_id="R-1", description="d", source_regulation="s",
        severity=Severity.HARD, action="reject", verified=False,
    )
    out = manager.handle(_envelope(_risk(0.05, "high"), _flags(hard)))
    assert out.payload["outcome"] == DecisionOutcome.REJECT.value
    assert out.payload["hard_flags"] == ["R-1"]


def test_hard_flag_with_escalate_action_never_auto_approves():
    manager = ManagerAgent(CONFIG)
    hard = ComplianceFlag(
        rule_id="R-2", description="d", source_regulation="s",
        severity=Severity.HARD, action="escalate", verified=False,
    )
    out = manager.handle(_envelope(_risk(0.05, "high"), _flags(hard)))
    assert out.payload["outcome"] == DecisionOutcome.ESCALATE.value


def test_soft_flag_recorded_but_does_not_block_auto_decision_by_default():
    manager = ManagerAgent(CONFIG)
    soft = ComplianceFlag(
        rule_id="R-3", description="d", source_regulation="s",
        severity=Severity.SOFT, action="annotate", verified=False,
    )
    out = manager.handle(_envelope(_risk(0.05, "high"), _flags(soft)))
    assert out.payload["outcome"] == DecisionOutcome.APPROVE.value
    assert "SOFT_FLAG:R-3" in out.payload["reason_codes"]


def test_soft_flag_escalates_when_config_says_so():
    config = ManagerConfig(**{**CONFIG.model_dump(), "escalate_on_soft_flag": True})
    manager = ManagerAgent(config)
    soft = ComplianceFlag(
        rule_id="R-4", description="d", source_regulation="s",
        severity=Severity.SOFT, action="annotate", verified=False,
    )
    out = manager.handle(_envelope(_risk(0.05, "high"), _flags(soft)))
    assert out.payload["outcome"] == DecisionOutcome.ESCALATE.value
