"""``PatchingResult.discarded``: the patches normalization discards, as records (issue #143)."""

import warnings

import numpy as np
import pytest

from cellpatcher import run_patching
from cellpatcher.config import CellPatcherConfig
from cellpatcher.discards import NO_FINITE_PIXELS, ZERO_INTENSITY_SPREAD, DiscardedPatch
from cellpatcher.orchestration import patch_run
from tests.helpers import file_run_config, named, write_tiff


def _config(mode, *, enabled=True, axes="YX"):
    config = CellPatcherConfig(mode=mode)
    config.common.image_axes, config.common.extract_arrays = axes, True
    config.normalization.enabled, config.normalization.scope = enabled, "patch"
    config.grid.tile_size = 8
    return config


def _run(images, config, **options):
    """Patch *images*; return the result and the text of the discard warning (None when there is none)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_patching(images=images, config=config, image_metadata=named(images), **options)
    texts = [str(item.message) for item in caught if "were discarded" in str(item.message)]
    return result, texts[0] if texts else None


def _cells():
    """Three objects: 1 textured, 2 constant, 3 without a finite pixel."""
    image = np.random.default_rng(0).random((40, 60), np.float32)
    labels = np.zeros((40, 60), np.int32)
    for number, x0 in enumerate((8, 26, 44), start=1):
        labels[16:24, x0:x0 + 8] = number
    image[labels == 2], image[labels == 3] = 0.5, np.nan
    return image, labels


def test_each_discarded_object_has_a_record_with_its_reason_and_name():
    image, labels = _cells()
    result, warning = _run([image], _config("cell"), masks=[labels])
    everything, _ = _run([image], _config("cell", enabled=False), masks=[labels])
    names = {patch.label_id: patch.patch_id for patch in everything.patches}
    assert [patch.label_id for patch in result.patches] == [1]
    assert result.discarded == [
        DiscardedPatch(names[2], "mask", 2, ZERO_INTENSITY_SPREAD),
        DiscardedPatch(names[3], "mask", 3, NO_FINITE_PIXELS),
    ]
    assert warning.startswith("2 patch(es) were discarded because they cannot be normalized from their own pixels")
    assert "label 2): zero intensity spread for" in warning and "label 3): no finite pixels in the region" in warning


@pytest.mark.parametrize("mode", ["grid", "random"])
def test_kept_and_discarded_patches_are_all_the_patches_and_none_is_left_out_of_the_records(mode):
    image = np.random.default_rng(0).integers(1, 999, (80, 80) if mode == "grid" else (10, 24)).astype(np.uint16)
    image[:, image.shape[1] // 2:] = 7
    config, plain = _config(mode), _config(mode, enabled=False)
    for each in (config, plain):
        each.random.n_patches, each.random.patch_size = 90, 6
    result, warning = _run([image], config)
    everything, _ = _run([image], plain)
    kept, dropped = [p.patch_id for p in result.patches], [d.patch_id for d in result.discarded]
    assert dropped and sorted(kept + dropped) == sorted(p.patch_id for p in everything.patches)
    assert {(d.object_set, d.label_id, d.reason) for d in result.discarded} == {(None, None, ZERO_INTENSITY_SPREAD)}
    assert warning.startswith(f"{len(dropped)} patch(es)")
    assert len(dropped) > 20 and warning.count("zero intensity spread") == 20  # the warning stops, not the records
    assert mode == "grid" or any(name.endswith("-n2") for name in dropped)  # a rectangle drawn twice


def test_a_file_run_lists_the_discarded_patches_of_every_plane_and_image(tmp_path):
    stack = np.random.default_rng(0).integers(1, 999, (2, 16, 16)).astype(np.uint16)
    stack[1, 8:, 8:] = 5
    for condition in ("a", "b"):
        write_tiff(tmp_path / "exp" / condition / "r1" / "image.tif", stack, "TYX")
    config = _config("grid")
    config.common.t_policy, config.common.image_axes = "all", "YX"
    file_run_config(config, tmp_path / "exp", "TYX")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = patch_run(tmp_path / "exp", config=config)
    assert [d.patch_id for d in result.discarded] == [f"{c}/r1/single/image/t0001/grid-y8-x8-h8-w8" for c in "ab"]


@pytest.mark.parametrize("enabled", [True, False])
def test_nothing_discarded_is_an_empty_list(enabled):
    image = np.random.default_rng(0).integers(1, 999, (16, 16)).astype(np.uint16)
    result, warning = _run([image], _config("grid", enabled=enabled))
    assert result.discarded == [] and warning is None
