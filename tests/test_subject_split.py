import numpy as np
import pytest

from mrs_denoising.data import DEFAULT_SUBJECT_SPLITS, validate_subject_splits


def test_default_subject_split_is_complete_and_disjoint():
    validate_subject_splits(DEFAULT_SUBJECT_SPLITS)
    train = set(DEFAULT_SUBJECT_SPLITS["train"])
    validation = set(DEFAULT_SUBJECT_SPLITS["validation"])
    test = set(DEFAULT_SUBJECT_SPLITS["test"])
    assert len(train) == 23
    assert len(validation) == 5
    assert len(test) == 5
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)
    assert train | validation | test == set(range(33))


def test_overlap_is_rejected():
    invalid = {name: list(ids) for name, ids in DEFAULT_SUBJECT_SPLITS.items()}
    invalid["test"][0] = invalid["train"][0]
    with pytest.raises(ValueError, match="overlap"):
        validate_subject_splits(invalid)
