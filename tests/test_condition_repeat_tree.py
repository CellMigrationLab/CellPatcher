import csv
from pathlib import Path

import numpy as np
import pytest

from cellpatcher.config import CellPatcherConfig, GridConfig
from cellpatcher.io import (
    SINGLE_BIOLOGICAL_REPEAT_LABEL,
    SINGLE_CONDITION_LABEL,
    SINGLE_TECHNICAL_REPEAT_LABEL,
    write_array,
)
from cellpatcher.orchestration import patch_run
from cellpatcher.pipeline import RUN_CONFIG_FILENAME, run_patching
from tests.helpers import load_run_config, make_synthetic_cell_image_and_labels, named
from tests.helpers import preprocessed_tree as _tree


def _write_image(path, shape=(16, 16)):
    write_array(path, np.ones(shape, dtype=np.float32), axes="YX")


def _leaves(result):
    """The result's patches by leaf: ``(condition, biological_repeat, technical_repeat)``."""
    found = {}
    for patch in result.patches:
        found.setdefault((patch.condition, patch.biological_repeat, patch.technical_repeat), []).append(patch)
    return found


def _rows(path):
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# patch_run
# ---------------------------------------------------------------------------


def test_tree_whole_fov_stamps_condition_repeat_and_mirrors_output(tmp_path):
    image_root = tmp_path / "raw_data"
    _write_image(image_root / "treated" / "2026_01_01" / "a.tif")
    _write_image(image_root / "control" / "c.tif")  # single-repeat

    cfg = CellPatcherConfig(mode="whole_fov")
    cfg.export.enabled = True
    cfg.export.image_format = "npy"
    cfg.common.output_dir = str(tmp_path / "out")

    result = _tree(image_root, config=cfg)
    assert set(_leaves(result)) == {
        ("control", SINGLE_BIOLOGICAL_REPEAT_LABEL, SINGLE_TECHNICAL_REPEAT_LABEL),
        ("treated", "2026_01_01", SINGLE_TECHNICAL_REPEAT_LABEL),
    }
    files = {row["condition"]: row["patch_file"] for row in _rows(tmp_path / "out" / "patches.csv")}
    assert files["treated"].startswith("treated/2026_01_01/")  # the patch files mirror the input layout
    assert files["control"].startswith(f"control/{SINGLE_BIOLOGICAL_REPEAT_LABEL}/")

    # original config passed in must not be mutated
    assert cfg.common.condition == SINGLE_CONDITION_LABEL
    assert cfg.common.output_dir == str(tmp_path / "out")


def test_tree_flat_root_stamps_single_condition_and_repeat(tmp_path):
    image_root = tmp_path / "experiment"
    _write_image(image_root / "a.tif")

    cfg = CellPatcherConfig(mode="whole_fov")
    cfg.export.enabled = True
    cfg.export.image_format = "npy"
    cfg.common.output_dir = str(tmp_path / "out")

    (patch,) = _tree(image_root, config=cfg).patches
    assert (patch.condition, patch.biological_repeat) == (SINGLE_CONDITION_LABEL, SINGLE_BIOLOGICAL_REPEAT_LABEL)
    assert patch.patch_file.startswith(f"{SINGLE_CONDITION_LABEL}/{SINGLE_BIOLOGICAL_REPEAT_LABEL}/")


def test_tree_cell_mode_explicit_and_single_repeat_with_mirrored_masks(tmp_path):
    image, labels, _ = make_synthetic_cell_image_and_labels(seed=5)
    image_root = tmp_path / "raw_data"
    mask_root = tmp_path / "masks"

    write_array(image_root / "treated" / "2026_01_01" / "img.tif", image, axes="YX")
    write_array(mask_root / "treated" / "2026_01_01" / "img_mask.tif", labels, axes="YX")
    write_array(image_root / "control" / "img.tif", image, axes="YX")
    write_array(mask_root / "control" / "img_mask.tif", labels, axes="YX")

    cfg = CellPatcherConfig(mode="cell")
    cfg.cell.patch_size = 24
    cfg.cell.exclude_border = True

    result = _tree(image_root, config=cfg, masks_root=mask_root)
    assert {leaf[:2] for leaf in _leaves(result)} == {("treated", "2026_01_01"), ("control", "single")}
    assert {(patch.image_file, patch.mask_file) for patch in result.patches} == {("img.tif", "img_mask.tif")}


def test_tree_cell_mode_mask_folder_with_several_masks_per_image(tmp_path):
    # Each mask folder holds every compartment's mask of each image (JUMP
    # style); config.matching.mask_type names the one to use (issue #45:
    # the preprocessing brick's mask types).
    image, labels, _ = make_synthetic_cell_image_and_labels(seed=5)
    image_root = tmp_path / "raw_data"
    mask_root = tmp_path / "masks"
    for leaf in ("treated/2026_01_01", "control/2026_01_01"):
        write_array(image_root / leaf / "img.tif", image, axes="YX")
        for suffix in ("_cells", "_nuclei", "_mito", "_nucleoli"):
            write_array(mask_root / leaf / f"img{suffix}.tif", labels, axes="YX")

    cfg = CellPatcherConfig(mode="cell")
    cfg.cell.patch_size = 24
    with pytest.raises(ValueError, match="4 mask types .cells, mito, nuclei, nucleoli.; set matching.mask_type"):
        _tree(image_root, config=cfg, masks_root=mask_root)

    cfg.matching.mask_type = "cells"
    cfg.export.enabled = True
    cfg.common.output_dir = str(tmp_path / "out")
    result = _tree(image_root, config=cfg, masks_root=mask_root)
    assert len(_leaves(result)) == 2
    assert {patch.mask_file for patch in result.patches} == {"img_cells.tif"}
    assert {patch.object_set for patch in result.patches} == {"cells"}
    # The setting is recorded with the run.
    restored = load_run_config(tmp_path / "out" / RUN_CONFIG_FILENAME)
    assert restored.matching.mask_type == "cells"


def test_tree_cell_mode_missing_mask_folder_raises_per_leaf(tmp_path):
    image, labels, _ = make_synthetic_cell_image_and_labels(seed=6)
    image_root = tmp_path / "raw_data"
    mask_root = tmp_path / "masks"

    write_array(image_root / "treated" / "img.tif", image, axes="YX")
    # no matching mask folder written under mask_root for "treated"
    mask_root.mkdir(parents=True)

    cfg = CellPatcherConfig(mode="cell")
    with pytest.raises(ValueError, match="reads masks, but the preprocessing run .* recorded none"):
        _tree(image_root, config=cfg, masks_root=mask_root)


def test_tree_grid_mode_ignores_mask_root_path(tmp_path):
    image_root = tmp_path / "raw_data"
    mask_root = tmp_path / "masks"
    _write_image(image_root / "control" / "c.tif")
    # mask_root exists but has nothing relevant -- grid mode must never touch it
    mask_root.mkdir(parents=True)

    cfg = CellPatcherConfig(mode="grid", grid=GridConfig(tile_size=8))
    assert _tree(image_root, config=cfg, masks_root=mask_root).patches


def test_tree_random_mode_mask_root_needs_a_mask_for_every_image(tmp_path):
    # Issue #45: the whole tree is paired at once with the preprocessing
    # brick's rule, so an image without a mask is refused, never sampled
    # without one; random mode without a mask root still samples everywhere.
    image_root = tmp_path / "raw_data"
    mask_root = tmp_path / "masks"
    write_array(image_root / "treated" / "img.tif", np.arange(64 * 64, dtype=np.float32).reshape(64, 64), axes="YX")
    sampling_mask = np.zeros((64, 64), dtype=np.uint8)
    sampling_mask[16:48, 16:48] = 1  # a sampling region: a binary mask, and described so
    write_array(mask_root / "treated" / "img_mask.tif", sampling_mask, axes="YX")
    write_array(image_root / "control" / "img.tif", np.arange(64 * 64, dtype=np.float32).reshape(64, 64), axes="YX")

    cfg = CellPatcherConfig(mode="random")
    cfg.random.n_patches = 3
    cfg.random.patch_size = 8
    with pytest.raises(ValueError, match=r"(?s)present in 1 of 2 images.*control/img.tif.*A_SCOPE_INCOMPLETE"):
        _tree(image_root, config=cfg, masks_root=mask_root, representations={"mask": "binary"})

    write_array(mask_root / "control" / "img_mask.tif", np.ones((64, 64), dtype=np.uint8), axes="YX")
    result = _tree(image_root, config=cfg, masks_root=mask_root, representations={"mask": "binary"})
    assert {leaf[0]: len(patches) for leaf, patches in _leaves(result).items()} == {"control": 3, "treated": 3}

    result = _tree(image_root, config=cfg)
    assert {leaf[0]: len(patches) for leaf, patches in _leaves(result).items()} == {"control": 3, "treated": 3}


def _combined_tree_config(tmp_path):
    cfg = CellPatcherConfig(mode="grid")
    cfg.grid.tile_size = 8
    cfg.export.enabled = True
    cfg.export.image_format = "npy"
    cfg.common.output_dir = str(tmp_path / "out")
    return cfg


def test_one_csv_and_config_at_the_output_root_cover_every_leaf(tmp_path):
    image_root = tmp_path / "raw_data"
    _write_image(image_root / "treated" / "2026_01_01" / "a.tif")
    _write_image(image_root / "control" / "c.tif")
    out = tmp_path / "out"

    result = _tree(image_root, config=_combined_tree_config(tmp_path))

    assert (out / "patches.csv").exists()
    assert (out / RUN_CONFIG_FILENAME).exists()
    assert not list(out.rglob("*/patches.csv"))
    assert not list(out.rglob(f"*/{RUN_CONFIG_FILENAME}"))

    rows = _rows(out / "patches.csv")
    assert len(rows) == len(result.patches) == 8
    assert {(row["condition"], row["biological_repeat"]) for row in rows} == {
        ("treated", "2026_01_01"),
        ("control", SINGLE_BIOLOGICAL_REPEAT_LABEL),
    }
    for row in rows:
        # patch_file stays relative to the CSV, now through the leaf folder.
        assert row["patch_file"].startswith(f"{row['condition']}/{row['biological_repeat']}/")
        assert (out / row["patch_file"]).exists()
        assert row["config_file"] == RUN_CONFIG_FILENAME
    assert result.metadata_file == str(out / "patches.csv")

    restored = load_run_config(out / RUN_CONFIG_FILENAME)
    assert restored.grid.tile_size == 8
    assert restored.common.output_dir == str(out)


def test_export_requires_an_output_folder(tmp_path):
    config = CellPatcherConfig(mode="grid")
    config.export.enabled = True
    with pytest.raises(ValueError, match="export.enabled=True requires common.output_dir"):
        patch_run(tmp_path, config=config)


def test_tree_progress_callback_reports_each_leaf_then_completion(tmp_path):
    image_root = tmp_path / "raw_data"
    _write_image(image_root / "a" / "x.tif")
    _write_image(image_root / "b" / "y.tif")
    calls = []

    _tree(
        image_root,
        config=CellPatcherConfig(mode="whole_fov"),
        progress=lambda done, total, leaf: calls.append((done, total, leaf.condition if leaf else None)),
    )
    assert calls == [(0, 2, "a"), (1, 2, "b"), (2, 2, None)]


def test_save_run_config_false_skips_run_config_json(tmp_path):
    cfg = CellPatcherConfig(mode="whole_fov")
    cfg.export.enabled = True
    cfg.export.image_format = "npy"
    cfg.export.save_run_config = False
    cfg.common.output_dir = str(tmp_path)

    result = run_patching(images=[np.ones((8, 8), dtype=np.float32)], config=cfg,
        image_metadata=named([np.ones((8, 8), dtype=np.float32)]))
    assert not (tmp_path / RUN_CONFIG_FILENAME).exists()
    assert (tmp_path / "patches.csv").exists()
    assert result.patches[0].config_file is None


# ---------------------------------------------------------------------------
# technical repeats: <condition>/<repeat>/<technical_repeat>/
# ---------------------------------------------------------------------------


def test_tree_stamps_technical_repeat_and_mirrors_it_in_the_output(tmp_path):
    image_root = tmp_path / "raw_data"
    for well in ("B02", "B03"):
        _write_image(image_root / "treated" / "2026_01_01" / well / "a.tif")
    _write_image(image_root / "control" / "2026_01_01" / "a.tif")

    cfg = CellPatcherConfig(mode="whole_fov")
    cfg.export.enabled = True
    cfg.export.image_format = "npy"
    cfg.common.output_dir = str(tmp_path / "out")

    result = _tree(image_root, config=cfg)
    assert set(_leaves(result)) == {
        ("control", "2026_01_01", SINGLE_TECHNICAL_REPEAT_LABEL),
        ("treated", "2026_01_01", "B02"),
        ("treated", "2026_01_01", "B03"),
    }
    out = tmp_path / "out"
    # Same image name in two wells: each leaf keeps its own folder, no overwrite.
    assert {Path(patch.patch_file).parent.as_posix() for patch in result.patches} == {
        "treated/2026_01_01/B02", "treated/2026_01_01/B03", "control/2026_01_01"
    }
    assert all((out / patch.patch_file).exists() for patch in result.patches)
    assert cfg.common.technical_repeat == SINGLE_TECHNICAL_REPEAT_LABEL  # the base config is not mutated


def test_tree_combined_csv_keeps_technical_repeats_apart(tmp_path):
    image_root = tmp_path / "raw_data"
    for well in ("B02", "B03"):
        _write_image(image_root / "treated" / "2026_01_01" / well / "a.tif")
    _write_image(image_root / "control" / "c.tif")
    out = tmp_path / "out"

    result = _tree(image_root, config=_combined_tree_config(tmp_path))
    rows = _rows(out / "patches.csv")
    assert len(rows) == len(result.patches)
    assert {(row["condition"], row["biological_repeat"], row["technical_repeat"]) for row in rows} == {
        ("treated", "2026_01_01", "B02"),
        ("treated", "2026_01_01", "B03"),
        ("control", SINGLE_BIOLOGICAL_REPEAT_LABEL, SINGLE_TECHNICAL_REPEAT_LABEL),
    }
    # Both wells hold a.npy, so patch ids repeat; the folder keeps the files distinct.
    assert len({row["patch_file"] for row in rows}) == len(rows)
    for row in rows:
        assert (out / row["patch_file"]).exists()
        if row["technical_repeat"] != SINGLE_TECHNICAL_REPEAT_LABEL:
            assert row["patch_file"].startswith(
                f"{row['condition']}/{row['biological_repeat']}/{row['technical_repeat']}/"
            )


def test_tree_cell_mode_finds_masks_in_mirrored_technical_repeat_folders(tmp_path):
    image, labels, _ = make_synthetic_cell_image_and_labels(seed=5)
    image_root, mask_root = tmp_path / "raw_data", tmp_path / "masks"
    for well in ("B02", "B03"):
        write_array(image_root / "treated" / "2026_01_01" / well / "img.tif", image, axes="YX")
        write_array(mask_root / "treated" / "2026_01_01" / well / "img_mask.tif", labels, axes="YX")

    cfg = CellPatcherConfig(mode="cell")
    cfg.cell.patch_size = 16
    result = _tree(image_root, config=cfg, masks_root=mask_root)
    assert [leaf[2] for leaf in _leaves(result)] == ["B02", "B03"]
    assert {p.mask_file for p in result.patches} == {"img_mask.tif"}


def test_tree_runs_wells_inside_a_biological_repeat_folder_named_single(tmp_path):
    image_root = tmp_path / "raw_data"
    _write_image(image_root / "ctrl" / "single" / "wellA" / "img1.tif")
    _write_image(image_root / "ctrl" / "single" / "wellB" / "img2.tif")

    result = _tree(image_root, config=CellPatcherConfig(mode="whole_fov"))
    stamped = {leaf: {p.image_file for p in patches} for leaf, patches in _leaves(result).items()}
    assert stamped == {
        ("ctrl", "single", "wellA"): {"img1.tif"},
        ("ctrl", "single", "wellB"): {"img2.tif"},
    }
