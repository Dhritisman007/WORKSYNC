"""Runs N collections cases end to end through the shared core and prints
decisions, reason codes and confirms the audit chain. Forces in a couple of
customers who really did enter SMA so the demo shows the model catching
something.

Run with: python -m worksync.verticals.collections.run_samples [n]
"""

from __future__ import annotations

import sys

from worksync.core.agents.analyst import AnalystAgent
from worksync.core.agents.audit import AuditLog
from worksync.core.agents.compliance import ComplianceAgent
from worksync.core.agents.manager import ManagerAgent, load_manager_config
from worksync.core.orchestrator import Orchestrator
from worksync.core.rule_engine.engine import load_ruleset
from worksync.tools.holdout import holdout_split
from worksync.verticals.collections.adapter import TARGET_COLUMN, row_to_case
from worksync.verticals.collections.model.risk_model import CollectionsRiskModel

AUDIT_PATH = "worksync/logs/audit/collections.jsonl"
MODEL_VERSION = "collections-lgbm-0.1.0"


def main(n: int = 20, seed: int = 42) -> None:
    # Demo cases are drawn from the *held-out* test split only. Sampling the
    # whole file would put ~80% training rows in the demo, and a model scoring
    # rows it was fitted on looks sharper than it is. See tools/holdout.py.
    sample = holdout_split("collections").sample(n, seed=seed, force_positive=2)

    ruleset = load_ruleset("worksync/verticals/collections/rules.yaml")
    config = load_manager_config("worksync/verticals/collections/manager_config.yaml")
    orchestrator = Orchestrator(
        analyst=AnalystAgent(CollectionsRiskModel()),
        compliance=ComplianceAgent(ruleset),
        manager=ManagerAgent(config),
        audit=AuditLog(AUDIT_PATH),
        model_version=MODEL_VERSION,
    )

    outcomes = {"approve": 0, "reject": 0, "escalate": 0}
    last_case_id = None
    for idx, row in sample.iterrows():
        case = row_to_case(row, idx)
        decision = orchestrator.run_case(case)
        outcomes[decision.outcome.value] += 1
        last_case_id = case.case_id
        print(
            f"{case.case_id:>24}  entered_sma={int(row[TARGET_COLUMN])}  "
            f"outcome={decision.outcome.value:<9}  prob={decision.risk_probability:.4f}  "
            f"band={decision.confidence_band:<7}  reasons={decision.reason_codes}"
        )

    print(f"\noutcome counts: {outcomes}")

    ok, bad_index = orchestrator.audit.verify_chain()
    all_entries = orchestrator.audit.read_all()
    print(f"audit log: {AUDIT_PATH}  ({len(all_entries)} entries, {len(all_entries) // 3} cases)")
    print(f"verify_chain() -> ok={ok}, first_bad_index={bad_index}")

    replay_ok = orchestrator.audit.replay(
        last_case_id, orchestrator.analyst, orchestrator.compliance, orchestrator.manager
    )
    print(f"replay({last_case_id!r}) -> {replay_ok}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    main(n)
