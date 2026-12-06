"""Tests for the security controls added in Phase 7.

These are not "does the feature run" tests. Each one encodes a property that,
if it quietly stopped holding, would leave a control that still looks present
while protecting nothing — which is the usual way this kind of mechanism
fails. The comments say which failure each test is standing guard over.
"""

from __future__ import annotations

import ast

import importlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from worksync.core.agents.audit import GENESIS_HASH, AuditLog, _hash_entry
from worksync.core.input_guard import (
    BOUNDS_FILENAME,
    UNRELIABLE_INPUT_BAND,
    InputBounds,
    InputGuard,
    NumericBound,
    load_guard,
)
from worksync.core.integrity import (
    IntegrityError,
    SealedArtifacts,
    build_manifest,
    manifest_path_for,
    verify_directory,
    write_manifest,
)
from worksync.core.rule_engine.engine import load_ruleset
from worksync.core.schemas.models import AgentName, AuditEntry, Vertical

VERTICALS = ["loan", "kyc_aml", "bnpl", "insurance", "collections", "credit_limit"]

ARTIFACT_DIRS = {v: Path(f"worksync/verticals/{v}/model/artifacts") for v in VERTICALS}

requires_artifacts = pytest.mark.skipif(
    not all(d.exists() for d in ARTIFACT_DIRS.values()),
    reason="trained artifacts not present",
)


# ---------------------------------------------------------------- integrity


@pytest.fixture
def sealed_copy(tmp_path: Path) -> Path:
    """An isolated copy of the loan artifacts, with its manifest.

    Copied rather than used in place because these tests deliberately
    corrupt artifacts, and a test that mutates the real model directory
    would be a worse problem than the one it is testing for.
    """
    src = Path("worksync/verticals/loan/model")
    if not (src / "artifacts").exists():
        pytest.skip("loan artifacts not present")
    shutil.copytree(src / "artifacts", tmp_path / "artifacts")
    shutil.copy(src / "artifacts.sha256", tmp_path / "artifacts.sha256")
    return tmp_path / "artifacts"


@requires_artifacts
@pytest.mark.parametrize("vertical", VERTICALS)
def test_every_vertical_is_sealed_and_verifies(vertical):
    # If this fails, inference for that vertical is unpickling unverified
    # files — i.e. the control is absent, not merely stale.
    digest = verify_directory(ARTIFACT_DIRS[vertical])
    assert len(digest) == 64


@pytest.mark.parametrize("vertical", VERTICALS)
def test_training_seals_after_writing_every_artifact(vertical):
    """`write_manifest` must be the last thing `train.py` writes.

    It originally ran before `metadata.json` was written, so the manifest
    sealed the *previous* run's metadata. Nothing caught it: training is
    deterministic, so the stale digest kept matching until a retrain actually
    changed the metrics — at which point a legitimate retrain looked like
    artifact tampering and every model in that vertical refused to load.

    A tripwire that only passes while nothing changes is not a tripwire, and
    `verify_directory` cannot catch this on its own: it is checked against
    whatever is on disk, which is consistent right up until the moment it
    matters. So the ordering is asserted in the source instead.
    """
    source = Path(f"worksync/verticals/{vertical}/model/train.py").read_text()
    tree = ast.parse(source)

    seal_lines, write_lines = [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        if isinstance(target, ast.Name) and target.id == "write_manifest":
            seal_lines.append(node.lineno)
        # joblib.dump(..., ARTIFACT_DIR / "x") and
        # (ARTIFACT_DIR / "x").write_text(...). Scoped to calls that name
        # ARTIFACT_DIR, so writing the report into docs/ afterwards is fine —
        # the manifest only has to cover the sealed directory.
        elif isinstance(target, ast.Attribute) and target.attr in {"dump", "write_text", "write_bytes"}:
            if "ARTIFACT_DIR" in ast.get_source_segment(source, node):
                write_lines.append(node.lineno)

    assert len(seal_lines) == 1, f"{vertical}: expected exactly one write_manifest call"
    assert write_lines, f"{vertical}: found no artifact writes to order against"
    assert seal_lines[0] > max(write_lines), (
        f"{vertical}/model/train.py seals at line {seal_lines[0]} but still writes "
        f"artifacts at line {max(write_lines)} — the manifest would not cover it"
    )


@requires_artifacts
@pytest.mark.parametrize("vertical", VERTICALS)
def test_manifests_are_not_gitignored(vertical):
    """The manifest is the trust anchor *because* it is version-controlled.

    `.gitignore` excludes the artifacts directory; if a future tidy-up moved
    the manifest inside it, or added a broader ignore rule, the digests would
    stop being tracked and tampering would no longer leave a reviewable diff
    — while every other test here continued to pass. Hence an explicit check.
    """
    import subprocess

    manifest = manifest_path_for(ARTIFACT_DIRS[vertical])
    assert manifest.exists(), f"{manifest} missing"
    result = subprocess.run(
        ["git", "check-ignore", str(manifest)], capture_output=True, text=True
    )
    assert result.returncode != 0, f"{manifest} is gitignored; it must be tracked"


def test_a_single_flipped_bit_is_detected(sealed_copy: Path):
    target = sealed_copy / "lgbm_calibrated.joblib"
    data = bytearray(target.read_bytes())
    data[-1] ^= 0xFF
    target.write_bytes(bytes(data))

    with pytest.raises(IntegrityError) as exc:
        SealedArtifacts(sealed_copy)
    assert "lgbm_calibrated.joblib" in str(exc.value)


def test_unsealed_artifact_on_disk_is_detected(sealed_copy: Path):
    # The substitution path that a digest-only check would miss: leave every
    # sealed file alone and add a new one beside them.
    (sealed_copy / "lgbm_sneaky.joblib").write_bytes(b"not really a model")
    with pytest.raises(IntegrityError) as exc:
        SealedArtifacts(sealed_copy)
    assert "lgbm_sneaky.joblib" in str(exc.value)


def test_missing_manifest_fails_closed(sealed_copy: Path):
    # Fail closed, not "warn and load anyway". An unsealed model must not run.
    manifest_path_for(sealed_copy).unlink()
    with pytest.raises(IntegrityError) as exc:
        SealedArtifacts(sealed_copy)
    assert "not sealed" in str(exc.value)


def test_deleted_artifact_is_detected(sealed_copy: Path):
    (sealed_copy / "preprocessor.joblib").unlink()
    with pytest.raises(IntegrityError):
        SealedArtifacts(sealed_copy)


def test_load_refuses_a_filename_outside_the_manifest(sealed_copy: Path):
    artifacts = SealedArtifacts(sealed_copy)
    (sealed_copy / "evil.pkl").write_bytes(b"payload")
    with pytest.raises(IntegrityError):
        artifacts.load("evil.pkl")


def test_appledouble_sidecars_are_neither_sealed_nor_reported(sealed_copy: Path):
    """macOS writes `._*` sidecars on the exFAT project drive constantly.

    They must be invisible to both halves of the mechanism. If only the
    builder skipped them, the verifier would report them as unsealed extras
    and every run on this machine would die with what looks like a tampering
    alert — a false alarm that teaches people to bypass the check.
    """
    (sealed_copy / "._lgbm_base.joblib").write_bytes(b"resource fork junk")
    assert "._lgbm_base.joblib" not in build_manifest(sealed_copy)
    verify_directory(sealed_copy)  # must not raise


def test_rewriting_the_manifest_changes_the_recorded_digest(sealed_copy: Path):
    """Documents the residual risk honestly, as an executable statement.

    An attacker who can write both the artifact and the manifest passes the
    check — content integrity is not authentication. What they cannot do is
    leave the *digest* unchanged, which is why the digest is recorded in the
    audit log and the manifest is tracked in git.
    """
    before = verify_directory(sealed_copy)
    target = sealed_copy / "lgbm_base.joblib"
    target.write_bytes(target.read_bytes() + b"\x00")
    write_manifest(sealed_copy)
    after = verify_directory(sealed_copy)
    assert after != before


# -------------------------------------------------------------- audit trail


def test_pre_existing_schema_1_0_0_entries_still_verify():
    """Adding fields to AuditEntry must not invalidate history.

    A hash chain commits to a serialization, so a new field changes the bytes
    that get hashed and silently breaks every prior entry. The digests added
    in 1.1.0 are therefore excluded when re-hashing a 1.0.0 entry. Without
    this, the project's central auditability claim would have been quietly
    false for every log written before Phase 7.
    """
    entry = AuditEntry(
        schema_version="1.0.0",
        case_id="loan-legacy-1",
        vertical=Vertical.LOAN,
        agent=AgentName.ANALYST,
        timestamp=datetime(2026, 10, 6, 10, 39, 42, tzinfo=timezone.utc),
        model_version="loan-lgbm-0.1.0",
        payload={"input": {}, "output": {}},
        prev_hash=GENESIS_HASH,
        entry_hash="",
    )
    legacy_hash = _hash_entry(entry, GENESIS_HASH)

    # The same entry with the 1.1.0 fields explicitly null must hash alike:
    # that is exactly the state a 1.0.0 line deserializes into today.
    same = entry.model_copy(update={"model_digest": None, "ruleset_digest": None})
    assert _hash_entry(same, GENESIS_HASH) == legacy_hash

    # But a 1.1.0 entry does commit to them, or recording them would be
    # decorative — an attacker could strip the digest and keep a valid chain.
    upgraded = entry.model_copy(update={"schema_version": "1.1.0"})
    with_digest = upgraded.model_copy(update={"model_digest": "a" * 64})
    assert _hash_entry(with_digest, GENESIS_HASH) != _hash_entry(upgraded, GENESIS_HASH)


def test_existing_audit_logs_on_disk_still_verify():
    log_dir = Path("worksync/logs/audit")
    # `._*` filtered for the same reason core.integrity filters it: the exFAT
    # project drive regenerates macOS AppleDouble sidecars continuously, and
    # `._loan.jsonl` is binary resource-fork data, not an audit log.
    logs = (
        sorted(p for p in log_dir.glob("*.jsonl") if not p.name.startswith("._"))
        if log_dir.exists()
        else []
    )
    if not logs:
        pytest.skip("no audit logs on disk")
    for path in logs:
        log = AuditLog(path)
        if not log.read_all():
            continue
        ok, bad_index = log.verify_chain()
        assert ok is True, f"{path.name} broke at entry {bad_index}"


def test_ruleset_digest_tracks_content_not_the_version_string(tmp_path: Path):
    """The point of the digest: `version` is self-reported and can go stale.

    Editing a threshold without bumping `version` is the realistic insider
    change — and the one a plain version string cannot record.
    """
    source = Path("worksync/verticals/loan/rules.yaml")
    original = load_ruleset(source)

    tampered_path = tmp_path / "rules.yaml"
    text = source.read_text()
    assert "version:" in text
    tampered_path.write_text(text + "\n# an edit that leaves `version` untouched\n")
    tampered = load_ruleset(tampered_path)

    assert tampered.version == original.version
    assert tampered.content_digest != original.content_digest


@requires_artifacts
def test_audit_entries_record_the_digests_of_what_actually_ran(tmp_path: Path):
    from worksync.core.agents.analyst import AnalystAgent
    from worksync.core.agents.compliance import ComplianceAgent
    from worksync.core.agents.manager import ManagerAgent, load_manager_config
    from worksync.core.orchestrator import Orchestrator
    from worksync.core.schemas.models import CaseRecord, RiskOutput, ShapAttribution

    class _Model:
        artifacts_digest = "b" * 64

        def predict(self, case: CaseRecord) -> RiskOutput:
            return RiskOutput(
                case_id=case.case_id,
                model_name="stub",
                model_version="0.0.0",
                risk_probability=0.5,
                confidence_band="high",
                top_attributions=[ShapAttribution(feature="x", value=0.0, contribution=0.0)],
            )

    ruleset = load_ruleset("worksync/verticals/loan/rules.yaml")
    orchestrator = Orchestrator(
        analyst=AnalystAgent(_Model()),
        compliance=ComplianceAgent(ruleset),
        manager=ManagerAgent(load_manager_config("worksync/verticals/loan/manager_config.yaml")),
        audit=AuditLog(tmp_path / "audit.jsonl"),
        model_version="stub-0.0.0",
    )
    orchestrator.run_case(
        CaseRecord(
            case_id="loan-sec-1",
            vertical=Vertical.LOAN,
            entity_id="e1",
            features={"income_total": 100000},
        )
    )

    entries = {e.agent: e for e in orchestrator.audit.read_all()}
    assert entries[AgentName.ANALYST].model_digest == "b" * 64
    assert entries[AgentName.COMPLIANCE].ruleset_digest == ruleset.content_digest
    ok, bad = orchestrator.audit.verify_chain()
    assert ok is True and bad is None


# -------------------------------------------------------------- input guard


@requires_artifacts
@pytest.mark.parametrize("vertical", VERTICALS)
def test_every_vertical_has_fitted_input_bounds(vertical):
    """`load_guard` returns None when bounds are absent — silently.

    That choice keeps a half-migrated checkout usable, and this test is the
    thing that stops it becoming permanent: a vertical with no bounds file
    runs with no input guard at all and nothing in the logs would say so.
    """
    path = ARTIFACT_DIRS[vertical] / BOUNDS_FILENAME
    assert path.exists(), f"{vertical}: run `python -m worksync.tools.fit_input_bounds`"
    bounds = InputBounds.load(path)
    assert bounds.vertical == vertical
    assert bounds.numeric, f"{vertical}: no numeric bounds were fitted"
    assert bounds.n_rows > 1000

    guard = load_guard(ARTIFACT_DIRS[vertical])
    assert guard is not None


@requires_artifacts
@pytest.mark.parametrize("vertical", VERTICALS)
def test_bounds_are_sealed_by_the_integrity_manifest(vertical):
    # Bounds an attacker can widen are not a control: setting hi=1e30 would
    # disable the guard while leaving every model file untouched.
    manifest = manifest_path_for(ARTIFACT_DIRS[vertical]).read_text()
    assert BOUNDS_FILENAME in manifest


@pytest.fixture
def guard() -> InputGuard:
    return InputGuard(
        InputBounds(
            vertical="dummy",
            fitted_on="2026-12-06",
            n_rows=10_000,
            lower_percentile=0.1,
            upper_percentile=99.9,
            numeric={
                "income": NumericBound(
                    lo=10_000, hi=900_000, observed_min=5_000,
                    observed_max=1_000_000, n_present=10_000,
                ),
                "age": NumericBound(
                    lo=21, hi=69, observed_min=21, observed_max=70, n_present=10_000,
                ),
            },
            categorical={"occupation": ["Laborers", "Core staff", "Managers"]},
        ),
        slack=0.25,
    )


def test_ordinary_values_are_not_flagged(guard):
    assert guard.check({"income": 250_000, "age": 35, "occupation": "Managers"}) == []


def test_values_at_the_observed_extremes_are_not_flagged(guard):
    """The bug that motivated gating on the observed range, not percentiles.

    Insurance's `deductible` has 300 as its observed minimum, below p0.1=400
    because that tier is rare. Percentile gating flagged the first real row
    of the dataset. A guard that rejects values the model provably saw is
    miscalibrated.
    """
    assert guard.check({"income": 5_000}) == []
    assert guard.check({"income": 1_000_000}) == []
    assert guard.check({"age": 70}) == []


@pytest.mark.parametrize(
    "missing",
    [None, float("nan"), "nan", "", "NaN", "  "],
    ids=["none", "float_nan", "str_nan", "empty", "mixed_case", "whitespace"],
)
def test_missing_values_are_never_findings(guard, missing):
    """The 48.6%-false-positive bug, pinned down.

    Checking only `value is None` missed pandas' float `nan`, so every
    applicant with no bureau record read as "injected a non-finite value" and
    every blank occupation read as "submitted an unseen category". Missing
    data is pervasive and legitimate here — every preprocessor imputes it on
    purpose — so absence must never look adversarial.
    """
    assert guard.check({"income": missing}) == []
    assert guard.check({"occupation": missing}) == []


def test_absurd_but_type_valid_numbers_are_flagged(guard):
    findings = guard.check({"income": 1e20})
    assert [f.kind for f in findings] == ["above_range"]
    assert findings[0].feature == "income"


def test_impossible_low_values_are_flagged(guard):
    assert [f.kind for f in guard.check({"age": 2})] == ["below_range"]


def test_infinity_is_flagged_even_though_nan_is_not(guard):
    # NaN is a missing-data marker these pipelines really produce; ±inf is not.
    assert [f.kind for f in guard.check({"income": float("inf")})] == ["non_finite"]


def test_unseen_category_is_flagged(guard):
    """The silent one: `OneHotEncoder(handle_unknown="ignore")` does not raise.

    An unrecognised category becomes an all-zeros row, i.e. "no information",
    and the model scores it without complaint. Nothing anywhere in the
    pipeline would otherwise record that this happened.
    """
    findings = guard.check({"occupation": "Astronaut"})
    assert [f.kind for f in findings] == ["unseen_category"]


def test_several_findings_are_all_reported(guard):
    findings = guard.check({"income": 1e20, "age": -1, "occupation": "Astronaut"})
    assert {f.feature for f in findings} == {"income", "age", "occupation"}


@requires_artifacts
def test_a_tampered_feature_escalates_end_to_end(tmp_path: Path):
    """The property that actually matters: a poisoned input reaches a human.

    Checked through the whole pipeline rather than on the guard alone,
    because the guard works by setting a confidence band listed in each
    vertical's `escalate_on_confidence_bands` — so it depends on the
    Manager's existing precedence to have any effect. A change to either side could
    break the link while both components still pass their own tests.
    """
    import pandas as pd

    from worksync.core.agents.analyst import AnalystAgent
    from worksync.core.agents.compliance import ComplianceAgent
    from worksync.core.agents.manager import ManagerAgent, load_manager_config
    from worksync.core.orchestrator import Orchestrator
    from worksync.core.schemas.models import DecisionOutcome
    from worksync.verticals.loan.adapter import row_to_case
    from worksync.verticals.loan.model.risk_model import LoanRiskModel

    data = Path("worksync/data/raw/loan/application_train.csv")
    if not data.exists():
        pytest.skip("loan data not present")

    orchestrator = Orchestrator(
        analyst=AnalystAgent(LoanRiskModel()),
        compliance=ComplianceAgent(load_ruleset("worksync/verticals/loan/rules.yaml")),
        manager=ManagerAgent(load_manager_config("worksync/verticals/loan/manager_config.yaml")),
        audit=AuditLog(tmp_path / "audit.jsonl"),
        model_version="loan-lgbm-0.1.0",
    )

    df = pd.read_csv(data).sample(n=30, random_state=3)
    cases = [row_to_case(row) for _, row in df.iterrows()]

    clean = [(c, orchestrator.run_case(c)) for c in cases]
    approved = [c for c, d in clean if d.outcome == DecisionOutcome.APPROVE]
    assert approved, "no case auto-approved, so there is nothing to subvert"

    tampered = approved[0].model_copy(deep=True)
    tampered.case_id += "-tampered"
    tampered.features["income_total"] = 1e20

    decision = orchestrator.run_case(tampered)
    assert decision.outcome == DecisionOutcome.ESCALATE
    assert decision.confidence_band == UNRELIABLE_INPUT_BAND

    ok, bad = orchestrator.audit.verify_chain()
    assert ok is True and bad is None


# ------------------------------------------------------------ upload limits


class _FakeUpload:
    """Stands in for Streamlit's UploadedFile: a file-like with .name/.size."""

    def __init__(self, name: str, data: bytes):
        import io

        self.name = name
        self.size = len(data)
        self._buf = io.BytesIO(data)

    def read(self, *a):
        return self._buf.read(*a)

    def seek(self, *a):
        return self._buf.seek(*a)

    def __iter__(self):
        return iter(self._buf)


def test_oversized_upload_is_rejected_before_parsing():
    """Size is checked on the byte count, not the parsed frame.

    Both `pd.read_csv` and `json.load` materialise the whole file, so a limit
    enforced after parsing is enforced after the harm.
    """
    from worksync.app.pipeline import MAX_UPLOAD_BYTES, UploadTooLarge, parse_uploaded_file

    payload = b"a,b\n" + b"1,2\n" * 10
    upload = _FakeUpload("big.csv", payload)
    upload.size = MAX_UPLOAD_BYTES + 1  # claim an oversized file

    with pytest.raises(UploadTooLarge) as exc:
        parse_uploaded_file(upload)
    assert "MiB" in str(exc.value)


def test_too_many_rows_is_rejected_not_silently_truncated():
    """Truncating would be worse than refusing.

    Scoring the first thousand rows of a ten-thousand-row file and reporting
    success would mean the operator believes cases were decided that never
    were — a correctness failure dressed as a resource limit.
    """
    from worksync.app.pipeline import MAX_UPLOAD_ROWS, UploadTooLarge, parse_uploaded_file

    rows = b"".join(b"%d,%d\n" % (i, i) for i in range(MAX_UPLOAD_ROWS + 50))
    with pytest.raises(UploadTooLarge) as exc:
        parse_uploaded_file(_FakeUpload("many.csv", b"a,b\n" + rows))
    assert "rows" in str(exc.value)


def test_too_many_columns_is_rejected():
    # The fuzzy vertical detector compares every uploaded column against every
    # vertical's expected columns, so column count drives its cost.
    from worksync.app.pipeline import MAX_UPLOAD_COLUMNS, UploadTooLarge, parse_uploaded_file

    n = MAX_UPLOAD_COLUMNS + 10
    header = ",".join(f"c{i}" for i in range(n)).encode()
    row = ",".join("1" for _ in range(n)).encode()
    with pytest.raises(UploadTooLarge) as exc:
        parse_uploaded_file(_FakeUpload("wide.csv", header + b"\n" + row + b"\n"))
    assert "columns" in str(exc.value)


def test_ordinary_uploads_still_parse():
    # The limits must not disturb the normal path.
    from worksync.app.pipeline import parse_uploaded_file

    csv = parse_uploaded_file(_FakeUpload("ok.csv", b"a,b\n1,2\n3,4\n"))
    assert list(csv.columns) == ["a", "b"] and len(csv) == 2

    one = parse_uploaded_file(_FakeUpload("ok.json", b'{"a": 1, "b": 2}'))
    assert len(one) == 1

    many = parse_uploaded_file(_FakeUpload("ok.json", b'[{"a": 1}, {"a": 2}]'))
    assert len(many) == 2
