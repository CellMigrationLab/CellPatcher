"""The shared normalization scope words in a run (normalization v0.9.0, Spec ADR 0011).

``plane`` is new: one Z and T plane of one image, grouped by the normalization brick's
``scope_groups`` from the rows of ``plane_histograms.parquet``. The fixtures are those of
``tests/test_normalization.py``.
"""

import numpy as np

from tests import test_normalization as base

experiment = base.experiment  # the fixture: three images of two T planes and two channels


def test_plane_scope_gives_each_t_plane_of_an_image_its_own_parameters(experiment):
    root, stacks, csv_path = experiment

    results = base._tree(root, base._config(csv_path, scope="plane"))

    groups = set()
    for leaf in results:
        for patch, array in zip(leaf.result.patches, leaf.result.patch_arrays, strict=True):
            plane = stacks[patch.source_relative_path][patch.t]
            lows, highs = plane.min(axis=(1, 2)), plane.max(axis=(1, 2))  # per channel, this T only
            raw = plane[:, patch.y0:patch.y1, patch.x0:patch.x1].astype(np.float64)
            np.testing.assert_allclose(array, (raw - lows[:, None, None]) / (highs - lows)[:, None, None], rtol=1e-6)
            assert patch.normalization_scope == "plane"
            groups.add(patch.normalization_group)
    assert len(groups) == 2 * len(base.IMAGES)  # two time points per image


def test_image_is_read_as_fov_in_a_run(experiment):
    root, _, csv_path = experiment
    config = base._config(csv_path, scope="fov")
    config.normalization.scope = "image"  # assigned after construction: the run's check reads it as fov

    results = base._tree(root, config)

    assert {patch.normalization_scope for leaf in results for patch in leaf.result.patches} == {"fov"}
