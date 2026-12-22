"""Random mode in a file run samples inside a mask only when the settings ask for it (issue #162).

Before, ``run_folder`` handed the run's *recorded* masks folder to the choice, so every run with masks
sampled inside them, and no setting turned it off. The masks folder only says where the masks are now.
"""

import csv
import shutil

import numpy as np
import pytest

from cellpatcher import run_folder
from tests.helpers import preprocess, write_tiff

SHAPE = (48, 64)
BLOCK = np.zeros(SHAPE, np.uint8)
BLOCK[30:44, 40:60] = 1


def _experiment(folder, kinds=("tissue",)):
    """Two images with a small block as the mask of each kind; the preprocessing run records the masks."""
    root, masks = folder / "experiment", folder / "masks"
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        write_tiff(root / "ctrl" / "rep1" / f"{name}.tif", rng.integers(0, 900, SHAPE).astype(np.uint16), "YX")
        for kind in kinds:
            write_tiff(masks / kind / "ctrl" / "rep1" / f"{name}.tif", BLOCK, "YX")
    given = {"masks": masks, "representations": dict.fromkeys(kinds, "binary")} if kinds else {}
    return root, masks, preprocess(root, output=folder / "run", **given)


def _patches(run, output, *, mask_type=None, fraction=None, **roots):
    """The rows of ``patches.csv`` of a random run: ``(position, y0, x0, mask_file)``."""
    settings = {"common": {"mode": "random"}, "random": {"patch_size": 6, "n_patches": 8, "seed": 3}}
    if mask_type is not None:
        settings["common"]["matching"] = {"mask_type": mask_type}
    if fraction is not None:
        settings["random"]["min_mask_fraction"] = fraction
    result = run_folder(run, output, settings=settings, **roots)
    with (result.output / "patches.csv").open(newline="", encoding="utf-8") as handle:
        return [(r["position_id"], int(r["y0"]), int(r["x0"]), r["mask_file"]) for r in csv.DictReader(handle)]


def _inside(rows):
    return [bool(BLOCK[y0:y0 + 6, x0:x0 + 6].any()) for _, y0, x0, _ in rows]


@pytest.fixture
def without_masks(tmp_path):
    """The patches of the same images in an experiment that has no masks at all."""
    _, _, run = _experiment(tmp_path / "plain", kinds=())
    return _patches(run, tmp_path / "plain_out")


@pytest.mark.parametrize("kinds", [("tissue",), ("tissue", "nuclei")])
def test_recorded_masks_do_not_restrict_a_run_that_asks_for_none(tmp_path, without_masks, kinds):
    _, _, run = _experiment(tmp_path / "masked", kinds)
    rows = _patches(run, tmp_path / "out")
    assert rows == without_masks and not all(_inside(rows))
    assert {mask_file for *_, mask_file in rows} == {""}


def test_a_moved_masks_folder_only_says_where_the_masks_are(tmp_path, without_masks):
    root, masks, run = _experiment(tmp_path / "masked")
    moved = tmp_path / "moved"
    shutil.move(masks, moved)
    assert _patches(run, tmp_path / "out", experiment_root=root, masks_root=moved) == without_masks


def test_the_mask_type_asks_for_the_sampling_mask(tmp_path):
    _, _, run = _experiment(tmp_path / "masked", ("tissue", "nuclei"))
    rows = _patches(run, tmp_path / "out", mask_type="tissue")
    assert len(rows) == 16 and all(_inside(rows)) and all(mask_file for *_, mask_file in rows)


def test_a_fraction_of_zero_excludes_nothing_and_asks_for_no_mask(tmp_path, without_masks):
    _, _, run = _experiment(tmp_path / "masked", ("tissue", "nuclei"))
    assert _patches(run, tmp_path / "out", fraction=0) == without_masks


def test_a_mask_fraction_asks_for_the_runs_only_mask(tmp_path):
    _, _, run = _experiment(tmp_path / "masked")
    rows = _patches(run, tmp_path / "out", fraction=0.5)
    assert len(rows) == 16 and all(BLOCK[y0:y0 + 6, x0:x0 + 6].mean() >= 0.5 for _, y0, x0, _ in rows)


def test_a_mask_fraction_never_picks_one_of_several_masks(tmp_path):
    _, _, run = _experiment(tmp_path / "masked", ("tissue", "nuclei"))
    with pytest.raises(ValueError, match="recorded 2 mask types"):
        _patches(run, tmp_path / "out", fraction=0.5)


# --- the run says it samples the whole image (owner decision of 2026-12-22) -------------------------------

NOTICE = "random patches are drawn from the whole image"


def _notices(run, output, mode="random", **kwargs):
    import warnings
    settings = {"common": {"mode": mode}, "random": {"patch_size": 6, "n_patches": 8, "seed": 3}}
    if kwargs.get("mask_type"):
        settings["common"]["matching"] = {"mask_type": kwargs["mask_type"]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")  # as a command line: the same notice once
        run_folder(run, output, settings=settings)
    return [str(w.message) for w in caught if NOTICE in str(w.message)]


def test_a_random_run_with_masks_and_no_mask_type_is_told_once(tmp_path):
    _, _, run = _experiment(tmp_path / "masked")
    notices = _notices(run, tmp_path / "out")
    assert len(notices) == 1 and "common.matching.mask_type" in notices[0]


def test_the_notice_is_not_shown_without_masks_with_a_mask_type_or_in_other_modes(tmp_path):
    _, _, plain = _experiment(tmp_path / "plain", kinds=())
    assert _notices(plain, tmp_path / "o1") == []
    _, _, run = _experiment(tmp_path / "masked")
    assert _notices(run, tmp_path / "o2", mask_type="tissue") == []
    assert _notices(run, tmp_path / "o3", mode="grid") == []


@pytest.mark.parametrize("asked", [{"mask_type": "tissue"}, {"fraction": 0.5}])
def test_the_parameters_per_group_never_say_a_named_mask_is_ignored(tmp_path, asked):
    """The table reads no mask, but the export samples inside it: the notice would be false (review jy, S1)."""
    import warnings

    from cellpatcher import CellPatcherConfig
    from cellpatcher.notebook_session import group_parameters_of_run, summarize_run

    _, _, run = _experiment(tmp_path / "masked")
    config = CellPatcherConfig(mode="random")
    config.normalization.enabled, config.normalization.scope = True, "fov"
    config.matching.mask_type, config.random.min_mask_fraction = asked.get("mask_type"), asked.get("fraction")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        group_parameters_of_run(config, summarize_run(run))
    assert not [w for w in caught if NOTICE in str(w.message)]


def test_a_fraction_of_zero_samples_the_whole_image_also_where_the_mask_is_empty(tmp_path, without_masks, monkeypatch):
    """Up to v0.12.0 this run read the empty mask and gave no patch (review jy, B1)."""
    monkeypatch.setattr("tests.test_random_mask_choice.BLOCK", np.zeros(SHAPE, np.uint8))
    _, _, run = _experiment(tmp_path / "masked")
    assert _patches(run, tmp_path / "out", fraction=0) == without_masks
