"""Shared, UI-agnostic logic for the demo app: the vertical registry, data
loading, upload parsing/detection, and the plain-English decision narrative.

Nothing in this module is Streamlit-specific except `st.cache_resource` /
`st.cache_data` decorators (caching is a cross-cutting concern, not a UI
one). Every page in `pages_src/` imports from here rather than duplicating
this logic, so there is exactly one place that knows how to build an
Orchestrator for a vertical.
"""

from __future__ import annotations

import os

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from worksync.core.agents.analyst import AnalystAgent
from worksync.core.agents.audit import AuditLog
from worksync.core.agents.compliance import ComplianceAgent
from worksync.core.agents.manager import ManagerAgent, load_manager_config
from worksync.core.orchestrator import CaseResult, Orchestrator
from worksync.core.review import PendingReview, ReviewQueue
from worksync.core.rule_engine.engine import load_ruleset
from worksync.core.input_guard import UNRELIABLE_INPUT_BAND
from worksync.core.schemas.models import CaseRecord, ComplianceFlags, Decision, RiskOutput, Severity

OUTCOME_STYLE = {
    "approve": {"accent": "#2f9e58", "bg": "#0f2419", "label": "Approved"},
    "reject": {"accent": "#e0564b", "bg": "#2a1513", "label": "Rejected"},
    "escalate": {"accent": "#e0a63a", "bg": "#2a2010", "label": "Escalated for review"},
}

PIPELINE_STEPS = [
    ("ingest", "Ingesting case record into the shared contract"),
    ("analyst", "Analyst agent — risk model + SHAP attribution"),
    ("compliance", "Compliance agent — evaluating ruleset"),
    ("manager", "Manager agent — applying decision policy"),
]


@dataclass
class VerticalSpec:
    label: str
    short_label: str
    icon: str
    data_desc: str
    model_desc: str
    rules_desc: str
    data_path: Path
    rules_path: str
    config_path: str
    audit_path: Path
    model_version: str
    load_risk_model: Callable[[], object]
    row_to_case: Callable[[pd.Series, int], CaseRecord]
    label_col: str | None  # ground-truth column, if any, for display only
    id_col: str | None = None  # raw column row_to_case reads as entity id, if any
    raw_columns: tuple[str, ...] = ()  # this vertical's expected raw source columns


def _loan_spec() -> VerticalSpec:
    from worksync.verticals.loan import adapter as loan_adapter
    from worksync.verticals.loan.model.risk_model import LoanRiskModel

    return VerticalSpec(
        label="Loan Approval",
        short_label="Loan",
        icon="◆",
        data_desc="Tabular application data (Home Credit)",
        model_desc="LightGBM + XGBoost, calibrated",
        rules_desc="RBI-style compliance rules",
        data_path=Path("worksync/data/raw/loan/application_train.csv"),
        rules_path="worksync/verticals/loan/rules.yaml",
        config_path="worksync/verticals/loan/manager_config.yaml",
        audit_path=Path("worksync/logs/audit/loan.jsonl"),
        model_version="loan-lgbm-0.1.0",
        load_risk_model=LoanRiskModel,
        row_to_case=lambda row, idx: loan_adapter.row_to_case(row),
        label_col="TARGET",
        id_col="SK_ID_CURR",
        raw_columns=tuple(loan_adapter.RAW_COLUMNS),
    )


def _kyc_aml_spec() -> VerticalSpec:
    from worksync.verticals.kyc_aml import adapter as kyc_adapter
    from worksync.verticals.kyc_aml.model.risk_model import KycAmlRiskModel

    return VerticalSpec(
        label="KYC / AML Onboarding",
        short_label="KYC/AML",
        icon="◆",
        data_desc="Identity + screening data (synthetic, seeded)",
        model_desc="LightGBM + XGBoost, calibrated",
        rules_desc="PEP / sanctions screening, AML rules",
        data_path=Path("worksync/data/raw/kyc_aml/applicants.csv"),
        rules_path="worksync/verticals/kyc_aml/rules.yaml",
        config_path="worksync/verticals/kyc_aml/manager_config.yaml",
        audit_path=Path("worksync/logs/audit/kyc_aml.jsonl"),
        model_version="kyc-aml-lgbm-0.1.0",
        load_risk_model=KycAmlRiskModel,
        row_to_case=lambda row, idx: kyc_adapter.row_to_case(row),
        label_col="high_risk_label",
        id_col="applicant_id",
        raw_columns=tuple(kyc_adapter.RAW_COLUMNS),
    )


def _bnpl_spec() -> VerticalSpec:
    from worksync.verticals.bnpl import adapter as bnpl_adapter
    from worksync.verticals.bnpl.model.risk_model import BnplRiskModel

    return VerticalSpec(
        label="Credit Card / BNPL",
        short_label="BNPL",
        icon="◆",
        data_desc="Transaction behaviour (Kaggle fraud data)",
        model_desc="LightGBM + XGBoost, calibrated",
        rules_desc="Amount-threshold rules",
        data_path=Path("worksync/data/raw/bnpl/creditcard.csv"),
        rules_path="worksync/verticals/bnpl/rules.yaml",
        config_path="worksync/verticals/bnpl/manager_config.yaml",
        audit_path=Path("worksync/logs/audit/bnpl.jsonl"),
        model_version="bnpl-lgbm-0.1.0",
        load_risk_model=BnplRiskModel,
        row_to_case=bnpl_adapter.row_to_case,
        label_col="Class",
        raw_columns=tuple(bnpl_adapter.RAW_COLUMNS),
    )


def _insurance_spec() -> VerticalSpec:
    from worksync.verticals.insurance import adapter as insurance_adapter
    from worksync.verticals.insurance.model.risk_model import InsuranceRiskModel

    return VerticalSpec(
        label="Insurance Claims",
        short_label="Insurance",
        icon="◆",
        data_desc="Claims data (Kaggle fraud data)",
        model_desc="LightGBM + XGBoost, calibrated",
        rules_desc="IRDAI-style rules",
        data_path=Path("worksync/data/raw/insurance/fraud_oracle.csv"),
        rules_path="worksync/verticals/insurance/rules.yaml",
        config_path="worksync/verticals/insurance/manager_config.yaml",
        audit_path=Path("worksync/logs/audit/insurance.jsonl"),
        model_version="insurance-lgbm-0.1.0",
        load_risk_model=InsuranceRiskModel,
        row_to_case=insurance_adapter.row_to_case,
        label_col="FraudFound_P",
        id_col="PolicyNumber",
        raw_columns=tuple(insurance_adapter.RAW_COLUMNS),
    )


def _collections_spec() -> VerticalSpec:
    from worksync.verticals.collections import adapter as collections_adapter
    from worksync.verticals.collections.model.risk_model import CollectionsRiskModel

    return VerticalSpec(
        label="Collections / Early Warning",
        short_label="Collections",
        icon="◐",
        data_desc="Repayment history (Home Credit behavioural files)",
        model_desc="LightGBM + XGBoost, calibrated",
        rules_desc="RBI SMA / IRACP rules",
        data_path=Path("worksync/data/processed/collections_features.csv"),
        rules_path="worksync/verticals/collections/rules.yaml",
        config_path="worksync/verticals/collections/manager_config.yaml",
        audit_path=Path("worksync/logs/audit/collections.jsonl"),
        model_version="collections-lgbm-0.1.0",
        load_risk_model=CollectionsRiskModel,
        row_to_case=collections_adapter.row_to_case,
        label_col=collections_adapter.TARGET_COLUMN,
        id_col="SK_ID_CURR",
        raw_columns=tuple(collections_adapter.RAW_COLUMNS),
    )


def _credit_limit_spec() -> VerticalSpec:
    from worksync.verticals.credit_limit import adapter as credit_limit_adapter
    from worksync.verticals.credit_limit.model.risk_model import CreditLimitRiskModel

    return VerticalSpec(
        label="Credit Limit Increase",
        short_label="Credit Limit",
        icon="◑",
        data_desc="Card behaviour (Home Credit card balances)",
        model_desc="LightGBM + XGBoost, calibrated",
        rules_desc="RBI Credit Card Directions",
        data_path=Path("worksync/data/processed/credit_limit_features.csv"),
        rules_path="worksync/verticals/credit_limit/rules.yaml",
        config_path="worksync/verticals/credit_limit/manager_config.yaml",
        audit_path=Path("worksync/logs/audit/credit_limit.jsonl"),
        model_version="credit-limit-lgbm-0.1.0",
        load_risk_model=CreditLimitRiskModel,
        row_to_case=credit_limit_adapter.row_to_case,
        label_col=credit_limit_adapter.TARGET_COLUMN,
        id_col="SK_ID_CURR",
        raw_columns=tuple(credit_limit_adapter.RAW_COLUMNS),
    )


VERTICALS: dict[str, Callable[[], VerticalSpec]] = {
    "loan": _loan_spec,
    "kyc_aml": _kyc_aml_spec,
    "bnpl": _bnpl_spec,
    "insurance": _insurance_spec,
    "collections": _collections_spec,
    "credit_limit": _credit_limit_spec,
}


@dataclass(frozen=True)
class VerticalContext:
    """Everything the read-only pages need, with **no risk model loaded**.

    Scoring a case needs the model. Reading the audit log, showing the grey
    band or counting rules does not — and five of the six pages only ever do
    the latter. They were all going through `get_orchestrator`, which
    instantiates the risk model: three artifacts unpickled and a SHAP
    `TreeExplainer` built.

    That was close to free on a laptop and expensive on the deployed
    instance, which runs on **0.15 of a CPU**. The Overview page is the worst
    case: it summarises every vertical, so landing on the app unpickled 18
    artifacts and built six explainers before rendering a single number, and
    held all six models resident afterwards — memory peaked at 479 MB of a
    512 MB limit.

    A model is now loaded only when a case is actually scored.
    """

    spec: VerticalSpec
    audit: AuditLog
    ruleset: Any
    manager_config: Any


@st.cache_resource(show_spinner=False)
def get_context(vertical_key: str) -> VerticalContext:
    """Audit log, ruleset and manager config for a vertical. No model."""
    spec = VERTICALS[vertical_key]()
    return VerticalContext(
        spec=spec,
        audit=AuditLog(spec.audit_path),
        ruleset=load_ruleset(spec.rules_path),
        manager_config=load_manager_config(spec.config_path),
    )


@st.cache_resource(show_spinner=False)
def get_orchestrator(vertical_key: str) -> tuple[Orchestrator, VerticalSpec]:
    """The full four-agent pipeline, risk model included.

    Only needed to *score* a case. Everything read-only should use
    `get_context`, which skips the model entirely.
    """
    spec = VERTICALS[vertical_key]()
    ruleset = load_ruleset(spec.rules_path)
    config = load_manager_config(spec.config_path)
    orchestrator = Orchestrator(
        analyst=AnalystAgent(spec.load_risk_model()),
        compliance=ComplianceAgent(ruleset),
        manager=ManagerAgent(config),
        audit=AuditLog(spec.audit_path),
        model_version=spec.model_version,
    )
    return orchestrator, spec


def read_only() -> bool:
    """True when this instance must not write to the audit log.

    The Reviewer Queue is the only page that writes, and it has no
    authentication: `reviewed_by` is a free-text attestation that nobody
    verifies. That is acceptable on a laptop and not acceptable on a public
    URL, where anyone who has the link could sign off escalated cases — hard
    flag overrides included — under any name they like.

    So a deployed instance runs read-only: the queue still renders, with its
    detail view, its override warnings and its history, because the design is
    the thing worth showing. It just will not accept a decision. Enabled by
    the `WORKSYNC_READ_ONLY` environment variable or a `read_only` entry in
    Streamlit secrets; off by default, so local development is unaffected.
    """
    if os.environ.get("WORKSYNC_READ_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    try:
        return bool(st.secrets.get("read_only", False))
    except Exception:
        # No secrets file configured — the normal local case.
        return False


#: Committed held-out slices, used when the full source data is absent —
#: which is the normal case on a deployed instance, since the six datasets
#: total 2.7 GB. Built by `tools/make_demo_slices.py`.
SAMPLE_SLICE_DIR = Path("worksync/data/samples")

#: Column carrying the source row index in a slice. Restored as the index so
#: a case id built from the row position (`bnpl-txn-<index>`) matches the one
#: the full dataset would produce. Without this, a slice row and an unrelated
#: row already in the audit log could share a case id, and the log would look
#: like it held two contradictory records for one case.
SLICE_INDEX_COLUMN = "_source_row"


@st.cache_data(show_spinner=False)
def load_data(vertical_key: str, data_path_str: str) -> pd.DataFrame | None:
    """The vertical's sample rows: the full dataset locally, the committed
    held-out slice on a deployment, or None if neither is present."""
    path = Path(data_path_str)
    if not path.exists():
        path = SAMPLE_SLICE_DIR / f"{vertical_key}.csv"
        if not path.exists():
            return None

    frame = pd.read_csv(path)
    if SLICE_INDEX_COLUMN in frame.columns:
        frame = frame.set_index(SLICE_INDEX_COLUMN)
        frame.index.name = None
    return frame


def artifacts_present(vertical_key: str) -> bool:
    artifact_dir = Path(f"worksync/verticals/{vertical_key}/model/artifacts")
    return (artifact_dir / "lgbm_calibrated.joblib").exists()


def _ensure_id(row: Any, id_col: str | None, idx: int) -> Any:
    """If the vertical reads a specific raw id column and the uploaded row
    doesn't have one, fill in a synthetic id so row_to_case doesn't produce
    a case_id like "loan-None". Works for both a pandas Series (sample
    dataset) and a plain dict (parsed JSON upload) — both support
    `.get`/`.copy()`/item assignment."""
    if id_col is None:
        return row
    value = row.get(id_col)
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        row = row.copy()
        row[id_col] = f"upload-{idx}"
    return row


#: Upload limits. An untrusted file is parsed in-process by pandas, so the
#: limits are what stand between a visitor and the app's memory. 8 MiB is
#: comfortably above any plausible case file (the largest sample CSV here is
#: a few hundred KiB) and far below what would exhaust a laptop.
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
#: Row cap. The app scores uploaded rows one at a time with SHAP, which costs
#: real time per row, so a large file is a denial-of-service against the demo
#: whether or not it was meant as one.
MAX_UPLOAD_ROWS = 1_000
#: Column cap. A pathological file with a hundred thousand columns would make
#: the fuzzy vertical detector — which compares every uploaded column against
#: every vertical's expected columns — quadratic enough to hang.
MAX_UPLOAD_COLUMNS = 500


class UploadTooLarge(ValueError):
    """An upload exceeded a resource limit. Distinct from a parse failure so
    the UI can say which happened: "this file is too big" and "this file is
    not valid CSV" need different fixes from the person uploading."""


def parse_uploaded_file(uploaded) -> pd.DataFrame:
    """Accepts a raw CSV (one or more rows) or JSON (one record, or a list
    of records) in the vertical's own raw column format — the same format
    its Kaggle/synthetic source file uses, not the engineered CaseRecord
    feature names. Returns a DataFrame so the rest of the app can treat an
    uploaded row exactly like a sample-dataset row.

    Size is checked *before* parsing, which is the whole point: `json.load`
    and `pd.read_csv` both materialise the file in memory, so a limit applied
    to the parsed result would be enforced after the damage. The row and
    column caps are then applied to the parsed frame, since neither is
    knowable from the byte count — a 2 MiB CSV can hold a million rows.
    """
    size = getattr(uploaded, "size", None)
    if size is not None and size > MAX_UPLOAD_BYTES:
        raise UploadTooLarge(
            f"file is {size / 1024 / 1024:.1f} MiB; the limit is "
            f"{MAX_UPLOAD_BYTES / 1024 / 1024:.0f} MiB"
        )

    name = uploaded.name.lower()
    if name.endswith(".json"):
        data = json.load(uploaded)
        records = data if isinstance(data, list) else [data]
        frame = pd.DataFrame(records)
    else:
        # nrows caps the parse itself rather than truncating afterwards, so an
        # enormous CSV is never fully read into memory. One extra row is read
        # so that "more rows than the limit" is distinguishable from "exactly
        # the limit", and reported rather than silently dropped.
        frame = pd.read_csv(uploaded, nrows=MAX_UPLOAD_ROWS + 1)

    if len(frame) > MAX_UPLOAD_ROWS:
        raise UploadTooLarge(
            f"file has more than {MAX_UPLOAD_ROWS:,} rows; submit a smaller batch"
        )
    if len(frame.columns) > MAX_UPLOAD_COLUMNS:
        raise UploadTooLarge(
            f"file has {len(frame.columns):,} columns; the limit is {MAX_UPLOAD_COLUMNS:,}"
        )
    return frame


_FUZZY_THRESHOLD = 0.88  # SequenceMatcher ratio; empirically high enough to
# catch typos/abbreviations without confusing two genuinely different
# column names (verified against every vertical's own raw_columns in
# test_pipeline_detection.py — no vertical's columns fuzzy-match another's).


def _normalize_col(name: str) -> str:
    """Case/whitespace/separator-insensitive form of a column name, so
    "Amt Income Total", "amt_income_total" and "AMT_INCOME_TOTAL" are all
    recognized as the same column."""
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def _match_columns(upload_columns: list[str], expected_columns: tuple[str, ...]) -> dict[str, str]:
    """Maps each uploaded column name to the canonical expected column name
    it matches, via exact-after-normalization first, then fuzzy matching
    for near-misses (typos, minor abbreviations). Each canonical column is
    claimed by at most one uploaded column. Returns {uploaded_name:
    canonical_name} for matched columns only.
    """
    expected_by_norm = {_normalize_col(c): c for c in expected_columns}
    mapping: dict[str, str] = {}
    claimed: set[str] = set()

    unmatched_uploads: list[str] = []
    for col in upload_columns:
        norm = _normalize_col(col)
        canonical = expected_by_norm.get(norm)
        if canonical and canonical not in claimed:
            mapping[col] = canonical
            claimed.add(canonical)
        else:
            unmatched_uploads.append(col)

    remaining_expected = [c for c in expected_columns if c not in claimed]
    for col in unmatched_uploads:
        norm = _normalize_col(col)
        best_canonical, best_score = None, 0.0
        for canonical in remaining_expected:
            score = SequenceMatcher(None, norm, _normalize_col(canonical)).ratio()
            if score > best_score:
                best_score, best_canonical = score, canonical
        if best_canonical and best_score >= _FUZZY_THRESHOLD:
            mapping[col] = best_canonical
            claimed.add(best_canonical)
            remaining_expected.remove(best_canonical)

    return mapping


@dataclass
class VerticalMatch:
    key: str
    label: str
    coverage: float  # fraction of that vertical's expected raw columns present in the upload
    overlap: int
    exact: int = 0
    fuzzy: int = 0
    distinctive: int = 0  # matched columns unique to this vertical (see _shared_columns)


@lru_cache(maxsize=1)
def _shared_columns() -> frozenset[str]:
    """Normalized column names that appear in more than one vertical's
    schema, and therefore carry no evidence about *which* vertical a file
    belongs to.

    This became necessary with the fifth vertical. Verticals 1-4 were built
    on four unrelated datasets, so their schemas happened to be disjoint and
    a raw column count was a perfectly good discriminator. Collections is
    derived from the same Home Credit source as the loan vertical and
    legitimately shares eight application-level columns (income, credit,
    annuity, gender, ...). Counting those as evidence made a clean loan file
    score 25-vs-8 against collections, which tripped the runner-up ratio and
    reported "ambiguous" for a file that is obviously a loan file.

    Shared columns still count towards `coverage` — they really are part of
    each vertical's input — but not towards deciding which vertical it is.
    """
    seen: dict[str, int] = {}
    for factory in VERTICALS.values():
        spec = factory()
        for col in {_normalize_col(c) for c in spec.raw_columns}:
            seen[col] = seen.get(col, 0) + 1
    return frozenset(col for col, count in seen.items() if count > 1)


def detect_vertical(columns: list[str]) -> list[VerticalMatch]:
    """Scores every vertical by how much of ITS expected raw-column schema
    is present in the uploaded file's headers, sorted best match first.

    This is a column-signature match, not a model: no training, no
    ambiguity resolution beyond "which schema does this look like". Matching
    is case/whitespace-insensitive and tolerates minor naming variation via
    fuzzy matching (`_match_columns`) — a header match is a faithful proxy
    for "will this adapter actually populate its features from this file"
    specifically *because* `canonicalize_uploaded_columns` below uses the
    exact same matching to rename the uploaded columns before the adapter
    ever sees them, so detection and actual data consumption never disagree.
    """
    matches = []
    for key, factory in VERTICALS.items():
        spec = factory()
        if not spec.raw_columns:
            continue
        mapping = _match_columns(columns, spec.raw_columns)
        exact = sum(
            1 for up, canon in mapping.items() if _normalize_col(up) == _normalize_col(canon)
        )
        fuzzy = len(mapping) - exact
        coverage = len(mapping) / len(spec.raw_columns)
        shared = _shared_columns()
        distinctive = sum(
            1 for canon in mapping.values() if _normalize_col(canon) not in shared
        )
        matches.append(
            VerticalMatch(
                key=key,
                label=spec.label,
                coverage=coverage,
                overlap=len(mapping),
                exact=exact,
                fuzzy=fuzzy,
                distinctive=distinctive,
            )
        )
    # Rank by distinctive matches first (evidence about *which* vertical),
    # then total matches, then coverage. Coverage alone measures data
    # completeness and favours verticals with small schemas.
    matches.sort(key=lambda m: (m.distinctive, m.overlap, m.coverage), reverse=True)
    return matches


MIN_EVIDENCE_COLUMNS = 3  # fewer matched columns than this could be coincidence
MAX_RUNNER_UP_RATIO = 0.25  # runner-up may match at most 25% as many columns as the winner
COMPLETE_DATA_COVERAGE = 0.6  # below this, the vertical is known but inputs are thin


@dataclass
class DetectionResult:
    """Two separate answers: *which* vertical (status) and *how complete* the
    data is for it (best.coverage). A partial loan file is unambiguously a
    loan file — incompleteness is a data-quality warning, not doubt."""

    status: str  # "declared" | "ambiguous" | "none"
    best: VerticalMatch | None
    runner_up: VerticalMatch | None
    matches: list[VerticalMatch]

    @property
    def data_complete(self) -> bool:
        return self.best is not None and self.best.coverage >= COMPLETE_DATA_COVERAGE


def classify_upload(columns: list[str]) -> DetectionResult:
    """Declares a vertical when the evidence is decisive: at least
    MIN_EVIDENCE_COLUMNS columns *distinctive to that vertical* match it,
    and no other vertical comes close (runner-up ≤ MAX_RUNNER_UP_RATIO ×
    the winner's distinctive matches). "ambiguous" is reserved for
    genuinely unclear files — too few matching columns, or two verticals
    both matching substantially.

    The decisiveness test counts distinctive matches rather than all
    matches (see `_shared_columns`): two verticals built from the same
    source data share columns that say nothing about which of the two a
    file is. Where no vertical has any distinctive column matched, the
    count falls back to total overlap so a file is not silently
    undecidable.
    """
    matches = detect_vertical(columns)
    best = matches[0] if matches else None
    runner_up = matches[1] if len(matches) > 1 else None

    def evidence(match: VerticalMatch | None) -> int:
        if match is None:
            return 0
        return match.distinctive if (best and best.distinctive) else match.overlap

    if best is None or best.overlap == 0:
        status = "none"
    elif evidence(best) >= MIN_EVIDENCE_COLUMNS and (
        runner_up is None or evidence(runner_up) <= evidence(best) * MAX_RUNNER_UP_RATIO
    ):
        status = "declared"
    else:
        status = "ambiguous"
    return DetectionResult(status=status, best=best, runner_up=runner_up, matches=matches)


def canonicalize_uploaded_columns(df: pd.DataFrame, vertical_key: str) -> pd.DataFrame:
    """Renames an uploaded DataFrame's columns to the vertical's canonical
    raw column names wherever `_match_columns` finds a match, so the
    adapter's exact-case lookups (e.g. `row.get("AMT_INCOME_TOTAL")`)
    succeed even when the upload used different casing, spacing, or a minor
    naming variant. Columns with no match pass through unchanged (and are
    simply ignored by the adapter, same as any other missing column)."""
    spec = VERTICALS[vertical_key]()
    if not spec.raw_columns:
        return df
    mapping = _match_columns(list(df.columns), spec.raw_columns)
    return df.rename(columns=mapping)


def _clean(text: str) -> str:
    return " ".join(text.split())


def build_narrative(result: CaseResult, grey_low: float, grey_high: float) -> str:
    outcome = result.decision.outcome.value
    prob = result.decision.risk_probability or 0.0
    band = result.decision.confidence_band or "unknown"
    reasons = result.decision.reason_codes
    flags_by_id = {f.rule_id: f for f in result.compliance.flags}
    hard = [flags_by_id[r] for r in result.decision.hard_flags if r in flags_by_id]

    sentences: list[str] = []

    if hard:
        cited = "; ".join(f"{f.rule_id} ({_clean(f.description)})" for f in hard)
        verb = "rejected" if outcome == "reject" else "escalated to a human reviewer"
        sentences.append(f"This case was {verb} because it triggered a hard compliance rule: {cited}.")
    elif outcome == "approve":
        sentences.append(
            f"This case was auto-approved: the model's risk score ({prob:.1%}) was clearly on the "
            f"low side with {band} confidence, and no compliance rule blocked it."
        )
    elif outcome == "reject":
        sentences.append(
            f"This case was auto-rejected: the model's risk score ({prob:.1%}) was clearly on the "
            f"high side with {band} confidence."
        )
    elif "GREY_BAND_SCORE" in reasons:
        sentences.append(
            f"This case was escalated because the risk score ({prob:.1%}) fell inside the "
            f"configured grey band ({grey_low:.0%}–{grey_high:.0%}), where the Manager agent is "
            "not authorized to decide automatically."
        )
    elif band == UNRELIABLE_INPUT_BAND:
        # Distinguished from ordinary low confidence on purpose. Both arrive
        # as reason code LOW_CONFIDENCE, but "the model is unsure" and "the
        # input is outside anything the model was trained on" call for
        # different things from the reviewer, and conflating them would hide
        # the more serious of the two.
        offenders = ", ".join(
            f"`{f['feature']}`" for f in result.risk.input_findings[:3]
        ) or "one or more fields"
        sentences.append(
            f"This case was escalated because its input could not be trusted to the model: "
            f"{offenders} fell outside the range of values the model was trained on, so its "
            f"score ({prob:.1%}) is an extrapolation rather than a prediction."
        )
    elif "LOW_CONFIDENCE" in reasons:
        sentences.append(
            f"This case was escalated because the model's confidence in this score ({band}) "
            "wasn't high enough to decide automatically."
        )
    else:
        sentences.append("This case was escalated for human review.")

    if result.risk.top_attributions:
        top = result.risk.top_attributions[0]
        direction = "pushed the risk score up" if top.contribution > 0 else "pulled the risk score down"
        sentences.append(f"The strongest signal behind the model's score was `{top.feature}`, which {direction}.")

    soft = [
        f for f in result.compliance.flags
        if f.severity == Severity.SOFT and f.rule_id not in result.decision.hard_flags
    ]
    if soft:
        ids = ", ".join(f.rule_id for f in soft)
        noun, verb = ("notes", "were") if len(soft) > 1 else ("note", "was")
        sentences.append(f"{len(soft)} additional {noun} {verb} recorded for reviewers: {ids}.")

    return " ".join(sentences)


def reconstruct_case_result(audit: AuditLog, case_id: str) -> CaseResult | None:
    """Rebuilds a full CaseResult (risk + compliance + decision) for ANY
    case previously logged — even from a past app run, since it reads only
    the persisted, hash-chained audit log, not in-memory session state.
    This is what makes the Audit Explorer able to show full case detail for
    historical cases, not just the one most recently run in this session.
    Returns None if the case's trace is incomplete (missing an agent step).
    """
    entries = {e.agent.value: e for e in audit.entries_for_case(case_id)}
    if not {"analyst", "compliance", "manager"} <= entries.keys():
        return None
    try:
        risk = RiskOutput.model_validate(entries["analyst"].payload["output"])
        compliance = ComplianceFlags.model_validate(entries["compliance"].payload["output"])
        decision = Decision.model_validate(entries["manager"].payload["output"])
    except Exception:
        return None
    return CaseResult(risk=risk, compliance=compliance, decision=decision)


def review_queue(vertical_key: str) -> ReviewQueue:
    """The queue for one vertical.

    Not cached: `st.cache_resource` would hand back a queue holding a stale
    view of the log, and this is the one object in the app that must always
    reflect what is on disk right now — a reviewer acting on a case someone
    else already signed off is exactly the failure a queue exists to stop.
    Construction is trivial; the audit log is read per call by design.
    """
    return ReviewQueue(get_context(vertical_key).audit)


#: Hard rules whose escalation is waiting on the *customer*, not on a
#: reviewer.
#:
#: CL-CONSENT-001 fires on every credit-limit case, because RBI (Digital
#: Lending) Directions, 2025 para 7(ii) forbids any automatic increase
#: "unless an explicit request is received, evaluated and kept on record
#: from the borrower". The assessment is finished and the recommendation
#: stands; what is missing is the cardholder asking. No reviewer can supply
#: that, so counting these cases as "awaiting review" overstates the
#: reviewer's backlog and buries the escalations somebody can actually act
#: on.
#:
#: This lives in the app layer deliberately. It changes nothing about the
#: decision, the Manager Agent, the Decision schema or the audit log — the
#: outcome really is `escalate` and is recorded as such. It is a
#: presentation distinction only. A `resolved_by:` field on the rule in
#: rules.yaml would express it better and per-vertical, but that is a
#: ruleset schema change; this is the smaller step.
#:
#: `test_customer_action_rules_name_real_rules` asserts every id here still
#: exists, so a renamed or deleted rule cannot leave this list silently
#: pointing at nothing.
CUSTOMER_ACTION_RULES = frozenset({"CL-CONSENT-001"})


def awaiting_customer(item: PendingReview) -> bool:
    """True when every hard flag on a pending case is waiting on the customer.

    Requires *all* hard flags to be customer-action rules: a credit-limit
    case that also tripped CL-ARREARS-001 has something a reviewer genuinely
    must look at, and must stay in the reviewer's queue.
    """
    return bool(item.hard_flags) and all(
        flag in CUSTOMER_ACTION_RULES for flag in item.hard_flags
    )


def split_pending_by_who_acts(
    pending: list[tuple[str, PendingReview]],
) -> tuple[list[tuple[str, PendingReview]], list[tuple[str, PendingReview]]]:
    """Partition a merged queue into (for the reviewer, for the customer).

    Order within each side is preserved, so both keep the merged queue's
    highest-risk-first sort.
    """
    reviewer, customer = [], []
    for key, item in pending:
        (customer if awaiting_customer(item) else reviewer).append((key, item))
    return reviewer, customer


def pending_across_verticals(
    vertical_keys: list[str] | None = None,
) -> list[tuple[str, PendingReview]]:
    """Every pending escalation across the selected verticals.

    Returned as `(vertical_key, item)` pairs because `PendingReview` carries
    a `Vertical` enum while the rest of the app addresses verticals by their
    registry key, and reconciling the two at each call site would be the
    sort of small mismatch that produces a KeyError in one page only.

    Sorted highest-risk-first across the whole set, so the merged queue uses
    the same rule each individual queue does rather than grouping by
    vertical and implying a priority between them that nobody chose.
    """
    keys = vertical_keys if vertical_keys is not None else list(VERTICALS.keys())
    merged: list[tuple[str, PendingReview]] = []
    for key in keys:
        try:
            merged.extend((key, item) for item in review_queue(key).pending())
        except FileNotFoundError:
            # A vertical with no audit log yet has nothing pending. Skipped
            # rather than raised: one unrun vertical must not blank the
            # whole queue.
            continue
    merged.sort(key=lambda pair: (-(pair[1].risk_probability or 0.0), pair[1].escalated_at))
    return merged


@dataclass
class VerticalAuditSummary:
    """Real, computed-from-disk summary of one vertical's audit log. Used by
    the Overview and System Health pages. `None` fields mean "no data yet" —
    never filled in with placeholders."""

    key: str
    label: str
    total_cases: int
    outcome_counts: dict[str, int]
    avg_risk_probability: float | None
    avg_processing_seconds: float | None
    chain_ok: bool | None
    last_entry_at: str | None


def summarize_audit_log(vertical_key: str) -> VerticalAuditSummary:
    context = get_context(vertical_key)
    spec = context.spec
    entries = context.audit.read_all()
    if not entries:
        return VerticalAuditSummary(
            key=vertical_key,
            label=spec.label,
            total_cases=0,
            outcome_counts={},
            avg_risk_probability=None,
            avg_processing_seconds=None,
            chain_ok=None,
            last_entry_at=None,
        )

    by_case: dict[str, list] = {}
    for e in entries:
        by_case.setdefault(e.case_id, []).append(e)

    outcome_counts: dict[str, int] = {}
    risk_values: list[float] = []
    durations: list[float] = []
    for case_id, case_entries in by_case.items():
        manager_entry = next((e for e in case_entries if e.agent.value == "manager"), None)
        analyst_entry = next((e for e in case_entries if e.agent.value == "analyst"), None)
        if manager_entry is None:
            continue
        outcome = manager_entry.payload.get("output", {}).get("outcome")
        if outcome:
            outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
        prob = manager_entry.payload.get("output", {}).get("risk_probability")
        if prob is not None:
            risk_values.append(prob)
        if analyst_entry is not None:
            durations.append((manager_entry.timestamp - analyst_entry.timestamp).total_seconds())

    ok, _ = context.audit.verify_chain()

    return VerticalAuditSummary(
        key=vertical_key,
        label=spec.label,
        total_cases=len(by_case),
        outcome_counts=outcome_counts,
        avg_risk_probability=(sum(risk_values) / len(risk_values)) if risk_values else None,
        avg_processing_seconds=(sum(durations) / len(durations)) if durations else None,
        chain_ok=ok,
        last_entry_at=entries[-1].timestamp.isoformat() if entries else None,
    )
