"""Properties a deployed instance depends on, which local development hides.

Everything here passes trivially on a laptop with the full 2.7 GB of source
data present. The deployment has none of it, so each of these is a thing that
would only break in the one environment nobody runs the test suite in.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from worksync.app.pipeline import SLICE_INDEX_COLUMN, VERTICALS, read_only
from worksync.core.integrity import read_manifest
from worksync.tools.holdout import VERTICALS as HOLDOUT_VERTICALS
from worksync.tools.make_demo_slices import INDEX_COLUMN, OUTPUT_DIR
from worksync.tools.holdout import holdout_split

ARTIFACT_FILES = ("lgbm_calibrated.joblib", "preprocessor.joblib", "feature_bounds.json", "metadata.json")


def test_read_only_is_off_by_default(monkeypatch):
    """Local development must be unaffected by the deployment switch.

    If this ever defaults to True, the Reviewer Queue silently stops
    accepting decisions on a developer's machine and the queue looks broken
    rather than locked.
    """
    monkeypatch.delenv("WORKSYNC_READ_ONLY", raising=False)
    assert read_only() is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " true "])
def test_read_only_recognises_the_usual_truthy_spellings(monkeypatch, value):
    monkeypatch.setenv("WORKSYNC_READ_ONLY", value)
    assert read_only() is True


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off"])
def test_read_only_does_not_trip_on_falsey_values(monkeypatch, value):
    monkeypatch.setenv("WORKSYNC_READ_ONLY", value)
    assert read_only() is False


@pytest.mark.parametrize("vertical", HOLDOUT_VERTICALS)
def test_a_committed_slice_exists_for_every_vertical(vertical):
    """Without these the deployed Case Submission page has nothing to show."""
    path = OUTPUT_DIR / f"{vertical}.csv"
    assert path.exists(), f"missing {path} — run tools.make_demo_slices"
    assert path.stat().st_size > 1_000


@pytest.mark.parametrize("vertical", HOLDOUT_VERTICALS)
def test_slice_carries_the_source_row_index(vertical):
    """The app rebuilds case ids from the row position.

    Several adapters name a case after its row (`bnpl-txn-<index>`). If the
    slice were renumbered, a deployed case id would point at a different
    record than the same id already in the committed audit log — the log
    would read as though it held two contradictory entries for one case.
    """
    path = OUTPUT_DIR / f"{vertical}.csv"
    with path.open(newline="") as handle:
        header = next(csv.reader(handle))

    assert header[0] == INDEX_COLUMN
    # The app and the builder must agree on the column name, or the index is
    # silently left as a feature column and case ids go back to positions.
    assert INDEX_COLUMN == SLICE_INDEX_COLUMN


@pytest.mark.parametrize("vertical", HOLDOUT_VERTICALS)
def test_slice_rows_were_held_out_of_training(vertical):
    path = OUTPUT_DIR / f"{vertical}.csv"
    with path.open(newline="") as handle:
        rows = [int(r[INDEX_COLUMN]) for r in csv.DictReader(handle)]

    held_out = set(holdout_split(vertical).rows.index.tolist())
    leaked = set(rows) - held_out
    assert leaked == set(), (
        f"{vertical}: slice contains {len(leaked)} training rows — the deployed "
        f"app would be scoring data the model was fitted on"
    )


@pytest.mark.parametrize("vertical", HOLDOUT_VERTICALS)
def test_sealed_artifacts_are_tracked_not_ignored(vertical):
    """A deployed instance cannot train: the training data is the 2.7 GB that
    stays out of git. So the artifacts themselves have to ship."""
    directory = Path(f"worksync/verticals/{vertical}/model/artifacts")
    for name in ARTIFACT_FILES:
        assert (directory / name).exists(), f"{vertical}: missing {name}"

    manifest = Path(f"worksync/verticals/{vertical}/model/artifacts.sha256")
    assert manifest.exists()
    sealed = read_manifest(manifest)
    for name in ARTIFACT_FILES:
        assert name in sealed, f"{vertical}: {name} is not covered by the manifest"


def test_requirements_are_pinned_exactly():
    """Floating pins and pickled models do not mix.

    The committed artifacts were produced by specific scikit-learn and
    LightGBM versions; unpickling an estimator under a different version
    warns or fails, and a deployment that loads a model under an untested
    library version is scoring with something nobody checked.
    """
    lines = [
        line.strip()
        for line in Path("requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines, "requirements.txt has no requirements"
    unpinned = [line for line in lines if "==" not in line]
    assert unpinned == [], f"unpinned dependencies would drift under the models: {unpinned}"


def test_every_vertical_in_the_app_has_a_slice():
    """`VERTICALS` in the app and the slice builder must not drift apart."""
    assert set(VERTICALS) == set(HOLDOUT_VERTICALS)
