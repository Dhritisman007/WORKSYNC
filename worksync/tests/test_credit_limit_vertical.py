"""Credit-limit-increase vertical tests.

Skipped automatically if the aggregated table or trained artifacts aren't
present (both gitignored — regenerate with
`python -m worksync.verticals.credit_limit.model.build_credit_limit_features`
then `python -m worksync.verticals.credit_limit.model.train`).
"""

from pathlib import Path

import pytest

from worksync.core.rule_engine.engine import evaluate_ruleset, load_ruleset
from worksync.core.schemas.models import Vertical
from worksync.verticals.credit_limit.adapter import engineer_features, row_to_case

RULES_PATH = "worksync/verticals/credit_limit/rules.yaml"
CONFIG_PATH = "worksync/verticals/credit_limit/manager_config.yaml"
ARTIFACT_DIR = Path("worksync/verticals/credit_limit/model/artifacts")
DATA_PATH = Path("worksync/data/processed/credit_limit_features.csv")

requires_artifacts = pytest.mark.skipif(
    not (ARTIFACT_DIR / "lgbm_calibrated.joblib").exists(),
    reason="model artifacts not present; run the credit_limit trainer",
)
requires_data = pytest.mark.skipif(
    not DATA_PATH.exists(), reason="credit_limit_features.csv not built yet"
)


def _good_cardholder(**overrides):
    row = {
        "SK_ID_CURR": 100006,
        "mean_utilisation": 0.25,
        "max_utilisation": 0.4,
        "utilisation_latest": 0.3,
        "utilisation_earliest": 0.2,
        "utilisation_trend": 0.1,
        "current_credit_limit": 90000.0,
        "min_credit_limit": 90000.0,
        "mean_balance": 22500.0,
        "max_balance": 36000.0,
        "paid_minimum_rate": 1.0,
        "mean_payment": 9000.0,
        "total_drawings": 54000.0,
        "mean_atm_share": 0.0,
        "drawings_count": 18,
        "dormant_months": 0,
        "dormant_rate": 0.0,
        "months_observed": 6,
        "n_cards": 1,
        "max_dpd_obs": 0,
        "mean_dpd_obs": 0.0,
        "limit_changed": 0,
        "limit_income_ratio": 0.3,
        "CODE_GENDER": "M",
        "AMT_INCOME_TOTAL": 300000.0,
        "AMT_ANNUITY": 20000.0,
        "NAME_INCOME_TYPE": "Working",
        "NAME_EDUCATION_TYPE": "Higher education",
        "age_years": 40.0,
        "employment_years": 10.0,
    }
    row.update(overrides)
    return row


def test_row_to_case_uses_the_credit_limit_vertical():
    case = row_to_case(_good_cardholder(), 0)
    assert case.vertical is Vertical.CREDIT_LIMIT
    assert case.entity_id == "100006"
    assert case.case_id == "credit_limit-100006"


def test_derived_booleans_are_real_python_bools():
    features = engineer_features(
        _good_cardholder(max_dpd_obs=4, limit_changed=1, dormant_rate=0.9)
    )
    assert features["currently_in_arrears"] is True
    assert features["limit_changed_recently"] is True
    assert features["card_dormant"] is True
    assert all(
        type(features[k]) is bool
        for k in ("currently_in_arrears", "limit_changed_recently", "card_dormant")
    )


def test_consent_rule_fires_even_for_a_model_cardholder():
    """RBI forbids a unilateral limit increase, so the consent rule is
    unconditional — a perfect payment history does not switch it off."""
    ruleset = load_ruleset(RULES_PATH)
    flags = evaluate_ruleset(ruleset, engineer_features(_good_cardholder()))
    fired = {f.rule_id: f for f in flags}
    assert "CL-CONSENT-001" in fired
    assert fired["CL-CONSENT-001"].severity.value == "hard"
    assert fired["CL-CONSENT-001"].action == "escalate"


def test_arrears_adds_a_second_hard_flag():
    ruleset = load_ruleset(RULES_PATH)
    flags = evaluate_ruleset(ruleset, engineer_features(_good_cardholder(max_dpd_obs=10)))
    hard = {f.rule_id for f in flags if f.severity.value == "hard"}
    assert hard == {"CL-CONSENT-001", "CL-ARREARS-001"}


def test_dormant_card_is_annotated():
    ruleset = load_ruleset(RULES_PATH)
    flags = evaluate_ruleset(ruleset, engineer_features(_good_cardholder(dormant_rate=0.9)))
    assert "CL-DORMANT-001" in {f.rule_id for f in flags}


def test_every_regulation_rule_has_a_checked_citation():
    ruleset = load_ruleset(RULES_PATH)
    for rule in ruleset.rules:
        if rule.basis == "regulation":
            assert rule.verified and rule.reference_url and rule.verified_on, rule.id
        else:
            assert rule.verified is False, rule.id


def test_no_rule_can_auto_reject():
    ruleset = load_ruleset(RULES_PATH)
    assert all(rule.action != "reject" for rule in ruleset.rules)


@requires_artifacts
@requires_data
def test_no_case_is_ever_auto_approved():
    """The regulatory constraint this whole vertical is built around: a
    limit increase can never be applied without the cardholder's consent,
    so no case may come back 'approve'. If this test ever fails, the system
    is claiming authority RBI does not allow it."""
    import pandas as pd

    from worksync.core.agents.analyst import AnalystAgent
    from worksync.core.agents.audit import AuditLog
    from worksync.core.agents.compliance import ComplianceAgent
    from worksync.core.agents.manager import ManagerAgent, load_manager_config
    from worksync.core.orchestrator import Orchestrator
    from worksync.verticals.credit_limit.model.risk_model import CreditLimitRiskModel

    orchestrator = Orchestrator(
        analyst=AnalystAgent(CreditLimitRiskModel()),
        compliance=ComplianceAgent(load_ruleset(RULES_PATH)),
        manager=ManagerAgent(load_manager_config(CONFIG_PATH)),
        audit=AuditLog("worksync/logs/audit/credit_limit_test.jsonl"),
        model_version="credit-limit-lgbm-0.1.0",
    )
    df = pd.read_csv(DATA_PATH, nrows=25)
    outcomes = [
        orchestrator.run_case(row_to_case(df.iloc[i], i)).outcome.value
        for i in range(len(df))
    ]
    assert set(outcomes) == {"escalate"}
    ok, bad = orchestrator.audit.verify_chain()
    assert ok and bad is None


@requires_artifacts
@requires_data
def test_score_still_ranks_cases_even_though_it_cannot_decide_them():
    """Every case escalates, but the score must still differentiate — it is
    what orders the reviewer's queue. A constant score would make the model
    decorative."""
    import pandas as pd

    from worksync.verticals.credit_limit.model.risk_model import CreditLimitRiskModel

    model = CreditLimitRiskModel()
    df = pd.read_csv(DATA_PATH, nrows=40)
    scores = [model.predict(row_to_case(df.iloc[i], i)).risk_probability for i in range(len(df))]
    assert len(set(scores)) > 5, "scores are nearly constant; model adds nothing to the queue"
