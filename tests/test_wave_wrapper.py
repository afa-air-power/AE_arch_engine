"""Contract tests for the reusable native WaveTrainer wrapper."""

import pytest

from training.wave_wrapper import WaveDataset, WaveExample


def records():
    return [
        {"id": i, "inputs": [[float(i), 0.0]], "target": [0.0, 0.0]}
        for i in range(10)
    ]


def test_dataset_validates_shape_and_finite_values():
    dataset = WaveDataset.from_records(records())
    assert dataset.width == 2
    with pytest.raises(ValueError, match="target width"):
        WaveExample(((1.0, 2.0),), (1.0,), "train")
    with pytest.raises(ValueError, match="finite"):
        WaveExample(((float("nan"), 0.0),), (0.0, 0.0), "train")


def test_deterministic_split_is_reproducible_and_disjoint():
    first = WaveDataset.from_records(records()).deterministic_split(seed=17)
    second = WaveDataset.from_records(records()).deterministic_split(seed=17)
    assert [x.split for x in first.examples] == [x.split for x in second.examples]
    assert {x.id for x in first.split("train")}.isdisjoint({x.id for x in first.split("test")})
    assert first.split("train") and first.split("val") and first.split("test")


def test_mask_must_be_binary():
    with pytest.raises(ValueError, match="binary"):
        WaveExample(((1.0, 2.0),), (0.0, 0.0), "train", (1.0, 0.5))
