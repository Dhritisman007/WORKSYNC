"""Guards the demo scripts against scoring their own training data.

`run_samples.py` used to draw its demo cases with `df.sample()` over the
whole dataset, so about four cases in five had been used to fit the model it
was being scored by. The printed probabilities were therefore partly
memorised, and those are the numbers that reach screenshots and the write-up.

Three things are checked, because the fix has three ways to rot:

1. The cheap label-only split `tools/holdout.py` uses really is the split
   `train.py` performs. This is the assumption the whole module rests on.
2. The reproduced split still matches what the sealed model was trained
   against — this is `holdout_split`'s own invariant, exercised per vertical.
3. No `run_samples.py` reads its dataset directly any more. Without this a
   future vertical copies the old pattern (they are near-copies of each
   other by design) and silently reintroduces the leak.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from worksync.tools.holdout import TEST_SIZE, VERTICALS, holdout_split


@pytest.mark.parametrize("vertical", VERTICALS)
def test_label_only_split_matches_the_real_training_split(vertical):
    """The split must not depend on the feature matrix.

    `tools/holdout.py` recovers the test rows from the labels alone, to avoid
    a full feature build for a 20-case demo. That is only valid because
    scikit-learn's stratified shuffle derives the partition from `y`,
    `test_size` and `random_state` and never inspects `X`. Asserted here
    rather than assumed, for every vertical, since a wrong answer silently
    hands a demo its training rows.
    """
    train = importlib.import_module(f"worksync.verticals.{vertical}.model.train")

    holdout = holdout_split(vertical)
    frame = holdout.frame
    y = frame[holdout.label].astype(int).to_numpy()

    # The call train.py actually makes, with the row positions carried along.
    features = train.build_feature_matrix(frame)
    *_, real_test_index = train_test_split(
        features, y, np.arange(len(frame)), test_size=TEST_SIZE, stratify=y,
        random_state=train.SEED,
    )

    assert np.array_equal(holdout.test_index, real_test_index)


@pytest.mark.parametrize("vertical", VERTICALS)
def test_holdout_matches_what_the_sealed_model_was_trained_against(vertical):
    holdout = holdout_split(vertical)  # raises HoldoutMismatch if it does not
    assert len(holdout.test_index) == len(holdout.rows) == len(holdout.y)
    assert len(holdout.test_index) == len(set(holdout.test_index.tolist()))


@pytest.mark.parametrize("vertical", VERTICALS)
def test_demo_sample_contains_no_training_rows(vertical):
    holdout = holdout_split(vertical)
    held_out = set(holdout.rows.index.tolist())

    sample = holdout.sample(20, seed=42, force_positive=2)

    assert len(sample) == 20
    leaked = set(sample.index.tolist()) - held_out
    assert leaked == set(), f"{vertical}: demo drew training rows {sorted(leaked)[:5]}"


@pytest.mark.parametrize("vertical", VERTICALS)
def test_forced_positives_are_also_held_out(vertical):
    """The demos force a couple of bad cases in so the hard rules fire.

    A forced row is still a scored row, so it has to come from the held-out
    set too — forcing one in from the training data would put exactly the
    rows the reader looks at hardest back on the wrong side of the split.
    """
    holdout = holdout_split(vertical)
    held_out = set(holdout.rows.index.tolist())

    sample = holdout.sample(20, seed=42, force_positive=2)
    positives = sample[sample[holdout.label].astype(int) == 1]

    assert set(positives.index.tolist()) <= held_out
    # Every vertical here has at least two positives in its test split, so the
    # demo should genuinely be exercising the bad-case path.
    assert len(positives) >= 2, f"{vertical}: demo forced no positive cases"


def test_sample_refuses_to_exceed_the_held_out_rows():
    holdout = holdout_split("kyc_aml")  # the smallest test split, 1000 rows
    with pytest.raises(ValueError, match="held out of training"):
        holdout.sample(len(holdout.rows) + 1)


@pytest.mark.parametrize("vertical", VERTICALS)
def test_run_samples_does_not_read_its_dataset_directly(vertical):
    """The demos must go through `holdout_split`, not `pd.read_csv`.

    The six `run_samples.py` files are deliberate near-copies, so the next
    vertical will be written by copying one. This fails loudly if that copy
    brings back the old whole-dataset sampling.
    """
    source = Path(f"worksync/verticals/{vertical}/run_samples.py").read_text()

    assert "read_csv" not in source, (
        f"{vertical}/run_samples.py reads its dataset directly — demo cases must "
        f"come from tools.holdout.holdout_split so they exclude training rows"
    )
    assert "holdout_split" in source
