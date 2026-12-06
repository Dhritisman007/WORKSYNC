"""Collections / early-warning vertical tests.

Skipped automatically if the aggregated table or the trained artifacts
aren't present locally (both are gitignored — regenerate with
`python -m worksync.verticals.collections.model.build_collections_features`
then `python -m worksync.verticals.collections.model.train`).
"""

from pathlib import Path

import pytest

from worksync.core.rule_engine.engine import evaluate_ruleset, load_ruleset
from worksync.core.schemas.models import Vertical
from worksync.verticals.collections.adapter import engineer_features, row_to_case

RULES_PATH = "worksync/verticals/collections/rules.yaml"
ARTIFACT_DIR = Path("worksync/verticals/collections/model/artifacts")
DATA_PATH = Path("worksync/data/processed/collections_features.csv")

requires_artifacts = pytest.mark.skipif(
    not (ARTIFACT_DIR / "lgbm_calibrated.joblib").exists(),
    reason="model artifacts not present; run the collections trainer",
)
requires_data = pytest.mark.skipif(
    not DATA_PATH.exists(), reason="collections_features.csv not built yet"
)


def _clean_row(**overrides):
    row = {
        "SK_ID_CURR": 100002,
        "max_dpd_obs": 0,
        "mean_dpd_obs": 0.0,
        "max_dpd_def_obs": 0,
        "months_in_arrears": 0,
        "months_observed": 6,
        "active_account_months": 6,
        "n_accounts": 1,
        "instalments_total": 24.0,
        "instalments_remaining": 12.0,
        "dpd_latest_month": 0,
        "dpd_trend": 0,
        "arrears_rate": 0.0,
        "completion_ratio": 0.5,
        "mean_days_late": -5.0,
        "max_days_late": 0.0,
        "late_payment_rate": 0.0,
        "short_payment_rate": 0.0,
        "min_pay_ratio": 1.0,
        "n_instalments_obs": 6,
        "CODE_GENDER": "F",
        "AMT_INCOME_TOTAL": 200000.0,
        "AMT_CREDIT": 500000.0,
        "AMT_ANNUITY": 25000.0,
        "NAME_INCOME_TYPE": "Working",
        "NAME_EDUCATION_TYPE": "Higher education",
        "NAME_FAMILY_STATUS": "Married",
        "age_years": 35.0,
        "employment_years": 5.0,
        "annuity_income_ratio": 0.125,
    }
    row.update(overrides)
    return row


def test_row_to_case_uses_the_collections_vertical_and_customer_id():
    case = row_to_case(_clean_row(), 0)
    assert case.vertical is Vertical.COLLECTIONS
    assert case.entity_id == "100002"
    assert case.case_id == "collections-100002"


def test_application_columns_are_renamed_to_the_shared_vocabulary():
    """A reviewer reading a loan case and a collections case should see the
    same words for the same things."""
    features = engineer_features(_clean_row())
    assert features["income_total"] == 200000.0
    assert features["credit_amount"] == 500000.0
    assert features["annuity_amount"] == 25000.0


def test_derived_booleans_are_real_python_bools():
    """Values arriving from pandas are numpy.bool_, which pydantic refuses
    to serialise — regression guard, same bug the other verticals hit."""
    features = engineer_features(_clean_row(dpd_latest_month=5, min_pay_ratio=0.4))
    assert features["currently_in_arrears"] is True
    assert features["payments_ever_short"] is True
    assert type(features["currently_in_arrears"]) is bool
    assert type(features["payments_ever_short"]) is bool


def test_clean_account_triggers_no_rules():
    ruleset = load_ruleset(RULES_PATH)
    flags = evaluate_ruleset(ruleset, engineer_features(_clean_row()))
    assert flags == []


def test_account_overdue_in_latest_month_escalates_on_the_sma_rule():
    ruleset = load_ruleset(RULES_PATH)
    flags = evaluate_ruleset(ruleset, engineer_features(_clean_row(dpd_latest_month=12)))
    fired = {f.rule_id: f for f in flags}
    assert "COLL-SMA-001" in fired
    assert fired["COLL-SMA-001"].severity.value == "hard"
    assert fired["COLL-SMA-001"].action == "escalate"


def test_chronic_arrears_escalates():
    ruleset = load_ruleset(RULES_PATH)
    flags = evaluate_ruleset(ruleset, engineer_features(_clean_row(arrears_rate=0.8)))
    assert "COLL-CONDUCT-001" in {f.rule_id for f in flags}


def test_every_regulation_rule_has_a_checked_citation():
    ruleset = load_ruleset(RULES_PATH)
    for rule in ruleset.rules:
        if rule.basis == "regulation":
            assert rule.verified and rule.reference_url and rule.verified_on, rule.id
        else:
            assert rule.verified is False, rule.id


def test_no_rule_can_auto_reject_a_collections_case():
    """Collections has no automated adverse action: an existing customer is
    never 'rejected'. Guards the policy that manager_config encodes."""
    ruleset = load_ruleset(RULES_PATH)
    assert all(rule.action != "reject" for rule in ruleset.rules)


@requires_artifacts
@requires_data
def test_model_scores_a_real_row_and_explains_it():
    import pandas as pd

    from worksync.verticals.collections.model.risk_model import CollectionsRiskModel

    df = pd.read_csv(DATA_PATH, nrows=5)
    case = row_to_case(df.iloc[0], 0)
    output = CollectionsRiskModel().predict(case)
    assert 0.0 <= output.risk_probability <= 1.0
    assert output.confidence_band in {"high", "medium", "low"}
    assert len(output.top_attributions) > 0


@requires_artifacts
@requires_data
def test_full_pipeline_never_auto_rejects():
    """End-to-end check of the one-sided decision policy: with
    grey_band_upper at 1.0, no case can come back as 'reject'."""
    import pandas as pd

    from worksync.core.agents.analyst import AnalystAgent
    from worksync.core.agents.audit import AuditLog
    from worksync.core.agents.compliance import ComplianceAgent
    from worksync.core.agents.manager import ManagerAgent, load_manager_config
    from worksync.core.orchestrator import Orchestrator
    from worksync.verticals.collections.model.risk_model import CollectionsRiskModel

    orchestrator = Orchestrator(
        analyst=AnalystAgent(CollectionsRiskModel()),
        compliance=ComplianceAgent(load_ruleset(RULES_PATH)),
        manager=ManagerAgent(
            load_manager_config("worksync/verticals/collections/manager_config.yaml")
        ),
        audit=AuditLog("worksync/logs/audit/collections_test.jsonl"),
        model_version="collections-lgbm-0.1.0",
    )
    df = pd.read_csv(DATA_PATH, nrows=25)
    outcomes = {
        orchestrator.run_case(row_to_case(df.iloc[i], i)).outcome.value
        for i in range(len(df))
    }
    assert "reject" not in outcomes
    assert outcomes <= {"approve", "escalate"}
    ok, bad = orchestrator.audit.verify_chain()
    assert ok and bad is None
