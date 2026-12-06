"""Tests for the demo app's shared pipeline logic (app/pipeline.py).

These exercise the parsing/id-filling helpers and the full pipeline against
an uploaded file directly — not through a browser — since the point is that
an uploaded raw CSV/JSON reaches the exact same orchestrator every sample-
dataset case does. Skipped automatically if a vertical's model artifacts
aren't present (same convention as the other vertical test files).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest

from worksync.app.pipeline import (
    VERTICALS,
    _ensure_id,
    canonicalize_uploaded_columns,
    detect_vertical,
    get_orchestrator,
    parse_uploaded_file,
)

SAMPLES_DIR = Path("worksync/samples")


class _FakeUpload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


def _kyc_artifacts_present() -> bool:
    return Path("worksync/verticals/kyc_aml/model/artifacts/lgbm_calibrated.joblib").exists()


def _loan_artifacts_present() -> bool:
    return Path("worksync/verticals/loan/model/artifacts/lgbm_calibrated.joblib").exists()


def test_parse_uploaded_csv():
    csv_bytes = b"a,b\n1,2\n3,4\n"
    df = parse_uploaded_file(_FakeUpload(csv_bytes, "case.csv"))
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_parse_uploaded_json_single_record():
    payload = json.dumps({"a": 1, "b": 2}).encode()
    df = parse_uploaded_file(_FakeUpload(payload, "case.json"))
    assert len(df) == 1
    assert df.iloc[0]["a"] == 1


def test_parse_uploaded_json_list_of_records():
    payload = json.dumps([{"a": 1}, {"a": 2}]).encode()
    df = parse_uploaded_file(_FakeUpload(payload, "cases.json"))
    assert len(df) == 2


def test_ensure_id_fills_missing_id_for_series():
    row = pd.Series({"amount": 100})
    filled = _ensure_id(row, "SK_ID_CURR", 7)
    assert filled["SK_ID_CURR"] == "upload-7"


def test_ensure_id_fills_missing_id_for_dict():
    row = {"amount": 100}
    filled = _ensure_id(row, "applicant_id", 3)
    assert filled["applicant_id"] == "upload-3"


def test_ensure_id_leaves_existing_id_alone():
    row = pd.Series({"SK_ID_CURR": 555})
    filled = _ensure_id(row, "SK_ID_CURR", 7)
    assert filled["SK_ID_CURR"] == 555


def test_ensure_id_noop_when_no_id_col():
    row = {"amount": 100}
    assert _ensure_id(row, None, 0) is row


@pytest.mark.skipif(not _kyc_artifacts_present(), reason="kyc_aml model artifacts not present")
def test_uploaded_kyc_json_with_sanctions_match_is_rejected():
    payload = json.dumps(
        {
            "age_years": 29,
            "country_of_residence": "IN",
            "id_type": "passport",
            "document_quality_score": 0.91,
            "address_match_score": 0.95,
            "selfie_liveness_score": 0.9,
            "device_risk_score": 0.05,
            "application_velocity_24h": 1,
            "pep_match": False,
            "sanctions_match": True,
            "adverse_media_hit": False,
        }
    ).encode()
    df = parse_uploaded_file(_FakeUpload(payload, "case.json"))

    spec = VERTICALS["kyc_aml"]()
    orchestrator, _ = get_orchestrator("kyc_aml")
    row = _ensure_id(df.iloc[0], spec.id_col, 0)
    case = spec.row_to_case(row, 0)

    assert case.entity_id == "upload-0"
    result = orchestrator.run_case_with_detail(case)
    assert result.decision.outcome.value == "reject"
    assert "KYC-SANCTIONS-001" in result.decision.hard_flags


@pytest.mark.skipif(not _loan_artifacts_present(), reason="loan model artifacts not present")
def test_uploaded_loan_csv_with_multiple_rows_runs_each_through_the_pipeline():
    csv_bytes = (
        b"NAME_CONTRACT_TYPE,CODE_GENDER,FLAG_OWN_CAR,FLAG_OWN_REALTY,AMT_INCOME_TOTAL,"
        b"AMT_CREDIT,AMT_ANNUITY,DAYS_BIRTH,DAYS_EMPLOYED,EXT_SOURCE_1,EXT_SOURCE_2,EXT_SOURCE_3\n"
        b"Cash loans,F,N,Y,120000,300000,15000,-9000,-1200,0.6,0.7,0.65\n"
        b"Cash loans,M,Y,N,45000,900000,60000,-8000,365243,0.1,0.15,0.2\n"
    )
    df = parse_uploaded_file(_FakeUpload(csv_bytes, "cases.csv"))
    assert len(df) == 2

    spec = VERTICALS["loan"]()
    orchestrator, _ = get_orchestrator("loan")
    outcomes = []
    for i in range(len(df)):
        row = _ensure_id(df.iloc[i], spec.id_col, i)
        case = spec.row_to_case(row, i)
        assert case.case_id == f"loan-upload-{i}"
        result = orchestrator.run_case_with_detail(case)
        outcomes.append(result.decision.outcome.value)

    assert all(o in {"approve", "reject", "escalate"} for o in outcomes)


def test_detect_vertical_recognizes_loan_sample():
    df = pd.read_csv(SAMPLES_DIR / "loan_sample.csv")
    matches = detect_vertical(list(df.columns))
    assert matches[0].key == "loan"
    assert matches[0].coverage > 0.9
    # Not "every other vertical scores zero": collections is built from the
    # same Home Credit source and legitimately shares application-level
    # columns. What must hold is that it matches none of loan's own
    # distinctive columns.
    assert all(m.distinctive == 0 for m in matches[1:])


def test_detect_vertical_recognizes_bnpl_sample():
    df = pd.read_csv(SAMPLES_DIR / "bnpl_sample.csv")
    matches = detect_vertical(list(df.columns))
    assert matches[0].key == "bnpl"
    assert matches[0].coverage == 1.0


def test_detect_vertical_recognizes_insurance_sample():
    df = pd.read_csv(SAMPLES_DIR / "insurance_sample.csv")
    matches = detect_vertical(list(df.columns))
    assert matches[0].key == "insurance"
    assert matches[0].coverage == 1.0


def test_detect_vertical_recognizes_kyc_aml_sample():
    with open(SAMPLES_DIR / "kyc_aml_sample.json") as f:
        records = json.load(f)
    matches = detect_vertical(list(records[0].keys()))
    assert matches[0].key == "kyc_aml"
    assert matches[0].coverage > 0.9


def test_detect_vertical_returns_zero_coverage_for_unrelated_columns():
    matches = detect_vertical(["foo", "bar", "baz"])
    assert all(m.coverage == 0 for m in matches)


def test_detect_vertical_is_case_and_spacing_insensitive():
    """A 'random' CSV rarely matches the exact header casing/spacing of the
    original source file — detection must still work."""
    df = pd.read_csv(SAMPLES_DIR / "loan_sample.csv")
    messy_columns = [c.lower().replace("_", " ") for c in df.columns]
    matches = detect_vertical(messy_columns)
    assert matches[0].key == "loan"
    assert matches[0].coverage > 0.9
    assert matches[0].fuzzy == 0  # normalization alone should resolve these, no fuzzy needed
    assert all(m.distinctive == 0 for m in matches[1:])


def test_detect_vertical_tolerates_minor_typos_via_fuzzy_matching():
    columns = ["AMT_INCOME_TOTA", "AMT_CREDT", "CODE_GENDER", "FLAG_OWN_CAR"]  # dropped letters
    matches = detect_vertical(columns)
    assert matches[0].key == "loan"
    assert matches[0].fuzzy >= 2


def test_no_vertical_fuzzy_matches_another_verticals_distinctive_columns():
    """Guards against the fuzzy matcher creating false cross-vertical
    positives. Stated in terms of *distinctive* columns: verticals built on
    the same source data (loan and collections) share real columns, so a
    plain coverage bound would be wrong rather than strict."""
    for key, factory in VERTICALS.items():
        spec = factory()
        if not spec.raw_columns:
            continue
        matches = detect_vertical(list(spec.raw_columns))
        top = matches[0]
        assert top.key == key, f"{key}'s own columns best-matched {top.key} instead"
        for m in matches:
            if m.key != key:
                assert m.distinctive == 0, (
                    f"{key}'s columns matched {m.distinctive} column(s) distinctive to {m.key}"
                )


def test_canonicalize_uploaded_columns_renames_messy_headers():
    df = pd.read_csv(SAMPLES_DIR / "loan_sample.csv")
    messy = df.rename(columns={c: c.lower().replace("_", " ") for c in df.columns})
    canonical = canonicalize_uploaded_columns(messy, "loan")
    assert "AMT_INCOME_TOTAL" in canonical.columns
    assert canonical.iloc[0]["AMT_INCOME_TOTAL"] == df.iloc[0]["AMT_INCOME_TOTAL"]


@pytest.mark.skipif(
    not Path("worksync/verticals/loan/model/artifacts/lgbm_calibrated.joblib").exists(),
    reason="loan model artifacts not present",
)
def test_messy_headers_still_produce_a_working_decision_not_just_a_correct_guess():
    """The point of canonicalization: a correctly-detected vertical must
    also actually consume the file's data, not just get its label right."""
    from worksync.app.pipeline import VERTICALS as _VERTICALS
    from worksync.app.pipeline import get_orchestrator

    df = pd.read_csv(SAMPLES_DIR / "loan_sample.csv")
    messy = df.rename(columns={c: c.lower().replace("_", " ") for c in df.columns})

    matches = detect_vertical(list(messy.columns))
    assert matches[0].key == "loan"

    canonical = canonicalize_uploaded_columns(messy, "loan")
    spec = _VERTICALS["loan"]()
    row = _ensure_id(canonical.iloc[0], spec.id_col, 0)
    case = spec.row_to_case(row, 0)

    # If canonicalization hadn't worked, every engineered feature would be
    # None/missing and this would still "run" but be meaningless — assert
    # real values actually made it through.
    assert case.features["income_total"] is not None
    assert case.features["credit_amount"] is not None

    orchestrator, _ = get_orchestrator("loan")
    result = orchestrator.run_case_with_detail(case)
    assert result.decision.outcome.value in {"approve", "reject", "escalate"}


def test_partial_file_is_declared_decisively_but_flagged_incomplete():
    """8 loan columns and nothing else is unambiguously a loan file — the
    vertical must be declared, with incompleteness reported separately."""
    from worksync.app.pipeline import classify_upload

    cols = ["Sk Id Curr", "Amt Income Total", "Amt Credit", "Amt Annuity",
            "Days Birth", "Code Gender", "Ext Source 2", "Ext Source 3", "Submitted By"]
    result = classify_upload(cols)
    assert result.status == "declared"
    assert result.best.key == "loan"
    assert result.data_complete is False


def test_full_sample_is_declared_and_complete():
    from worksync.app.pipeline import classify_upload

    df = pd.read_csv(SAMPLES_DIR / "insurance_sample.csv")
    result = classify_upload(list(df.columns))
    assert result.status == "declared"
    assert result.best.key == "insurance"
    assert result.data_complete is True


def test_generic_columns_shared_by_verticals_stay_ambiguous():
    """Columns like Age/Sex (insurance) and Time/Amount (BNPL) aren't enough
    evidence to declare anything — must not be forced into a vertical."""
    from worksync.app.pipeline import classify_upload

    result = classify_upload(["Age", "Sex", "Time", "Amount"])
    assert result.status == "ambiguous"


def test_unrelated_file_is_not_a_vertical():
    from worksync.app.pipeline import classify_upload

    result = classify_upload(["Employee ID", "Department", "Salary", "Joining Date"])
    assert result.status == "none"


def test_every_verticals_own_schema_is_declared_as_itself():
    from worksync.app.pipeline import classify_upload

    for key, factory in VERTICALS.items():
        spec = factory()
        result = classify_upload(list(spec.raw_columns))
        assert result.status == "declared", key
        assert result.best.key == key


def test_columns_shared_between_verticals_are_not_treated_as_evidence():
    """loan and collections are built from the same Home Credit source and
    share application-level columns. Those columns must not decide which
    vertical a file is — only columns distinctive to one of them may."""
    from worksync.app.pipeline import _shared_columns, classify_upload, detect_vertical

    shared = _shared_columns()
    assert "amt_income_total" in shared  # in both loan and collections
    assert "ext_source_2" not in shared  # loan only

    # A file of nothing but shared columns cannot decide between them.
    assert classify_upload(
        ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "CODE_GENDER"]
    ).status == "ambiguous"

    # `max_dpd_obs` is NOT a good discriminator: collections and
    # credit_limit both aggregate it from the same source. Columns shared
    # by two verticals are shared no matter how behavioural they look.
    assert "max_dpd_obs" in shared

    # Columns genuinely unique to collections do settle it.
    decided = classify_upload(
        ["AMT_INCOME_TOTAL", "arrears_rate", "dpd_trend", "late_payment_rate"]
    )
    assert decided.status == "declared"
    assert decided.best.key == "collections"
    assert decided.runner_up.distinctive == 0


def test_collections_sample_is_declared_not_confused_with_loan():
    from worksync.app.pipeline import VERTICALS, classify_upload

    spec = VERTICALS["collections"]()
    result = classify_upload(list(spec.raw_columns))
    assert result.status == "declared"
    assert result.best.key == "collections"
    assert result.runner_up.distinctive == 0


def test_every_page_module_is_reachable_from_the_navigation():
    """A page nobody can navigate to is dead code that still looks shipped.

    Checked by reading `streamlit_app.py` as text rather than by importing
    it, because importing executes `st.set_page_config` and `st.navigation`,
    which need a live Streamlit runtime.
    """
    import pathlib

    pages_dir = pathlib.Path("worksync/app/pages_src")
    modules = {
        p.stem
        for p in pages_dir.glob("*.py")
        if p.stem != "__init__" and not p.name.startswith("._")
    }
    shell = pathlib.Path("worksync/app/streamlit_app.py").read_text()

    unreachable = sorted(m for m in modules if f"{m}.render" not in shell)
    assert unreachable == [], f"page module(s) not registered in navigation: {unreachable}"


def test_case_submission_offers_every_vertical():
    """All six verticals must be submittable, not just the first four.

    The selector was `zip(st.columns(4), VERTICALS.keys())`, and zip stops at
    the shorter argument — so collections and credit_limit, added as verticals
    5 and 6, silently disappeared from this page. Nothing looked broken: they
    were wired up correctly and still reached by the Reviewer Queue and Models
    & Bands. They just could not be submitted, and the page gave no hint that
    anything was missing.

    (An earlier version of this docstring also claimed they still appeared on
    Overview. They did not — that page had the identical `zip(st.columns(4),
    ...)` and was dropping the same two cards. See the two tests below.)

    Rendering the page and counting the picker buttons is what catches it;
    reading the code is what missed it for two verticals.
    """
    import streamlit as st
    from worksync.app.pipeline import VERTICALS
    import worksync.app.pages_src.case_submission as page

    picked = []
    original = st.button

    def record(label, *args, key=None, **kwargs):
        if key and key.startswith("pick-"):
            picked.append(key.removeprefix("pick-"))
        return False

    st.button = record
    try:
        page._step_select_vertical()
    finally:
        st.button = original

    assert picked == list(VERTICALS), (
        f"Case Submission offers {picked}, but the app has {list(VERTICALS)} — "
        f"missing: {sorted(set(VERTICALS) - set(picked))}"
    )


def test_overview_shows_a_card_for_every_vertical():
    """The landing page had the same truncation as Case Submission.

    `zip(st.columns(4), summaries)` dropped the collections and credit_limit
    cards from "By vertical", so the first page anyone sees reported on four
    of six verticals — and the caption underneath said "all four verticals".
    Rendering the page and looking for each label is what catches it.
    """
    import streamlit as st
    from worksync.app.pipeline import VERTICALS, summarize_audit_log
    import worksync.app.pages_src.overview as page

    html = []
    original = st.markdown
    st.markdown = lambda body, *a, **k: html.append(str(body))
    try:
        page.render()
    finally:
        st.markdown = original

    rendered = "\n".join(html)
    labels = {key: summarize_audit_log(key).label for key in VERTICALS}
    missing = [key for key, label in labels.items() if label not in rendered]

    assert missing == [], (
        f"Overview renders no card for {missing} — the page covers "
        f"{len(labels) - len(missing)} of {len(labels)} verticals"
    )
    # The caption must not hard-code a count that goes stale on the next one.
    assert "all four verticals" not in rendered


@pytest.mark.parametrize("count", [0, 1, 3, 4, 5, 6, 9])
def test_card_grid_yields_every_item(count):
    """The property the two pages above were silently missing.

    Checked across lengths either side of a row boundary, since the bug only
    appears once the list is longer than one row.
    """
    from worksync.app import design

    items = list(range(count))
    yielded = [item for _, item in design.card_grid(items, per_row=4)]
    assert yielded == items


def test_no_page_zips_columns_against_a_list():
    """`zip(st.columns(n), items)` truncates to n. Ban the shape outright.

    This bug landed twice, in two pages, and survived 277 tests both times
    because the result is a page that renders cleanly and just omits things.
    The pages are near-copies of each other, so the third occurrence would
    arrive the same way: by copying one of them.
    """
    import ast
    from pathlib import Path

    def is_st_columns(node):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "columns"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "st"
        )

    # Parsed, not grepped: the shape is described in prose in a comment and a
    # docstring, and a regex flags those as if they were the bug.
    offenders = []
    for path in sorted(Path("worksync/app").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "zip"
                and any(is_st_columns(arg) for arg in node.args)
            ):
                offenders.append(f"{path}:{node.lineno}")

    assert offenders == [], (
        "zip() against st.columns() drops items past the column count — "
        f"use design.card_grid instead: {offenders}"
    )


def test_customer_action_rules_name_real_rules():
    """`CUSTOMER_ACTION_RULES` holds rule ids as plain strings.

    Nothing in the type system ties them to the rule sets, so renaming or
    deleting a rule would leave this list pointing at an id that no longer
    exists — and the symptom would be silent: those cases would quietly
    rejoin the reviewer's queue with no error anywhere.
    """
    from worksync.app.pipeline import CUSTOMER_ACTION_RULES, VERTICALS, get_context

    known = set()
    for key in VERTICALS:
        known.update(rule.id for rule in get_context(key).ruleset.rules)

    unknown = sorted(CUSTOMER_ACTION_RULES - known)
    assert unknown == [], f"CUSTOMER_ACTION_RULES names rules that do not exist: {unknown}"


def test_customer_action_rules_are_hard_and_escalate():
    """A customer-action rule only reaches the queue via the hard-flag branch.

    `awaiting_customer` reads `hard_flags`, so a rule listed here that was
    soft, or that rejected rather than escalated, would never match and the
    split would silently do nothing.
    """
    from worksync.app.pipeline import CUSTOMER_ACTION_RULES, VERTICALS, get_context

    for key in VERTICALS:
        for rule in get_context(key).ruleset.rules:
            if rule.id in CUSTOMER_ACTION_RULES:
                assert rule.severity.value == "hard", f"{rule.id} is not a hard rule"
                assert rule.action == "escalate", f"{rule.id} does not escalate"


def test_a_case_needing_a_reviewer_too_stays_in_the_reviewer_queue():
    """Partial match must not move a case out of the reviewer's queue.

    A credit-limit case that also trips CL-ARREARS-001 has something a human
    genuinely must judge. Requiring *every* hard flag to be customer-action
    is what makes that safe, and it is the condition most likely to be
    loosened by someone simplifying the helper.
    """
    from datetime import datetime, timezone

    from worksync.app.pipeline import awaiting_customer
    from worksync.core.review import PendingReview
    from worksync.core.schemas.models import Vertical

    def item(flags):
        return PendingReview(
            case_id="c",
            vertical=Vertical.CREDIT_LIMIT,
            escalated_at=datetime.now(timezone.utc),
            hard_flags=flags,
        )

    assert awaiting_customer(item(["CL-CONSENT-001"])) is True
    assert awaiting_customer(item(["CL-CONSENT-001", "CL-ARREARS-001"])) is False
    # No hard flag at all means it escalated on the score or the input guard,
    # which is squarely the reviewer's.
    assert awaiting_customer(item([])) is False


def test_the_split_keeps_every_case_exactly_once():
    """A partition must not lose or duplicate a pending case.

    The headline KPI is built from the two halves, so a case dropped here
    would simply stop being counted as outstanding anywhere.
    """
    from worksync.app.pipeline import pending_across_verticals, split_pending_by_who_acts

    pending = pending_across_verticals()
    for_reviewer, for_customer = split_pending_by_who_acts(pending)

    assert len(for_reviewer) + len(for_customer) == len(pending)
    assert [p for p in pending if p in for_reviewer or p in for_customer] == pending
    # And the real log should exercise both sides, or this test proves little.
    assert for_customer, "no customer-action cases in the committed audit log"
