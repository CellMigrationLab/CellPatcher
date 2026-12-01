"""``PatchRegion.source_relative_path``: the image's real path under the experiment root.

See docs/normalization_contract.md §2 and §10.
"""

import csv
from dataclasses import fields

import numpy as np
import pytest

from cellpatcher.config import CellPatcherConfig, GridConfig
from cellpatcher.io import write_array
from cellpatcher.pipeline import run_patching
from cellpatcher.types import PatchRegion
from tests.helpers import named, passed_on, preprocess, write_tiff
from tests.helpers import preprocessed_folder as run_folder
from tests.helpers import preprocessed_tree as run_tree

# patches.csv header before source_relative_path was added; existing columns
# must keep these names and this order.
_EARLIER_HEADER = [
    "patch_id", "image_id", "mode", "condition", "biological_repeat", "technical_repeat",
    "position_id", "image_file", "mask_file", "y0", "y1", "x0", "x1", "height", "width",
    "z0", "z1", "t", "c", "label_id", "center_y", "center_x", "center_z", "touches_border",
    "area_px", "patch_file", "output_height", "output_width", "config_file", "valid", "reason",
]


def _write_image(path, value=1.0, shape=(16, 16)):
    write_array(path, np.full(shape, value, dtype=np.float32), axes="YX")


def _grid_config(output_dir=None):
    config = CellPatcherConfig(mode="grid", grid=GridConfig(tile_size=8))
    if output_dir is not None:
        config.common.output_dir = str(output_dir)
        config.export.enabled = True
    return config


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def test_field_is_appended_after_all_existing_fields():
    names = [f.name for f in fields(PatchRegion)]
    # The normalization fields of Milestone 3 come after it.
    assert names[names.index("reason") + 1] == "source_relative_path"
    assert PatchRegion(patch_id="p", y1=1, x1=1).source_relative_path is None


def test_csv_appends_the_column_and_keeps_earlier_columns(tmp_path):
    _write_image(tmp_path / "images" / "a.tif")
    run_folder(tmp_path / "images", config=_grid_config(tmp_path / "out"))

    header, rows = _read_csv(tmp_path / "out" / "patches.csv")
    assert header[: len(_EARLIER_HEADER) + 1] == [*_EARLIER_HEADER, "source_relative_path"]
    assert {row["source_relative_path"] for row in rows} == {"a.tif"}


def test_flat_folder_run_uses_the_file_name(tmp_path):
    _write_image(tmp_path / "images" / "b.tif")
    _write_image(tmp_path / "images" / "a.tif")

    result = run_folder(tmp_path / "images", config=_grid_config())
    assert {patch.source_relative_path for patch in result.patches} == {"a.tif", "b.tif"}
    for patch in result.patches:
        assert patch.source_relative_path == patch.image_file


def test_tree_run_uses_the_real_location_not_the_output_folder(tmp_path):
    root = tmp_path / "experiment"
    _write_image(root / "control" / "img.tif")
    _write_image(root / "treated" / "2026_01_01" / "img.tif")
    _write_image(root / "treated" / "2026_01_02" / "B02" / "field.tif")
    _write_image(root / "treated" / "2026_01_02" / "B03" / "field.tif")

    results = run_tree(root, config=_grid_config())

    by_folder = {
        leaf.relative_folder: {patch.source_relative_path for patch in leaf.result.patches}
        for leaf in results
    }
    assert by_folder == {
        # Output folder control/single, but the image sits directly in control/.
        "control/single": {"control/img.tif"},
        "treated/2026_01_01": {"treated/2026_01_01/img.tif"},
        # Same file name in two technical repeats: different paths.
        "treated/2026_01_02/B02": {"treated/2026_01_02/B02/field.tif"},
        "treated/2026_01_02/B03": {"treated/2026_01_02/B03/field.tif"},
    }


def test_flat_root_tree_run_uses_the_file_name(tmp_path):
    root = tmp_path / "experiment"
    _write_image(root / "a.tif")

    results = run_tree(root, config=_grid_config())
    assert {patch.source_relative_path for patch in results[0].result.patches} == {"a.tif"}


def test_combined_tree_csv_records_the_column(tmp_path):
    root = tmp_path / "experiment"
    _write_image(root / "control" / "img.tif")
    _write_image(root / "treated" / "2026_01_01" / "img.tif")

    run_tree(root, config=_grid_config(tmp_path / "out"), combine_metadata=True)

    _, rows = _read_csv(tmp_path / "out" / "patches.csv")
    assert {row["source_relative_path"] for row in rows} == {"control/img.tif", "treated/2026_01_01/img.tif"}


def test_run_patching_takes_it_from_image_metadata():
    images = [np.ones((16, 16), dtype=np.float32)] * 2
    metadata = [{"source_relative_path": "control/a.tif", "position_id": "P1"}, {"position_id": "P2"}]

    result = run_patching(images=images, config=_grid_config(), image_metadata=metadata)
    paths = {patch.image_id: patch.source_relative_path for patch in result.patches}
    assert paths == {"image_0000": "control/a.tif", "image_0001": None}


def test_run_patching_without_metadata_leaves_it_empty():
    result = run_patching(images=[np.ones((16, 16), dtype=np.float32)], config=_grid_config(),
        image_metadata=named([np.ones((16, 16), dtype=np.float32)]))
    assert all(patch.source_relative_path is None for patch in result.patches)


def test_split_channel_patches_keep_it(tmp_path):
    root = tmp_path / "experiment"
    write_tiff(root / "control" / "rgb.tif", np.ones((2, 16, 16), dtype=np.float32), "CYX")
    config = _grid_config()
    config.extraction.split_channels = True

    results = run_tree(root, config=config, axes="CYX")
    patches = results[0].result.patches
    assert {patch.c for patch in patches} == {0, 1}
    assert {patch.source_relative_path for patch in patches} == {"control/rgb.tif"}


def _linked_tree(tmp_path):
    # Images stored in a hidden folder of the experiment, gathered into a
    # <condition>/<biological_repeat> tree of links: a file link per image, and a
    # linked repeat folder. Since preprocessing v0.4.0rc4 links are followed only
    # inside the experiment folder (link_outside_folder), so the store is inside it;
    # discovery ignores the dot-folder itself, so each image is found once.
    root = tmp_path / "experiment"
    store = root / ".raw"
    _write_image(store / "plate1" / "a.tif", value=1.0)
    _write_image(store / "plate1" / "b.tif", value=2.0)
    _write_image(store / "plate2" / "c.tif", value=3.0)
    (root / "control" / "2026_01_01").mkdir(parents=True)
    for name in ("a.tif", "b.tif"):
        (root / "control" / "2026_01_01" / name).symlink_to(store / "plate1" / name)
    (root / "treated").mkdir()
    (root / "treated" / "2026_01_01").symlink_to(store / "plate2", target_is_directory=True)
    return root


def test_tree_of_links_records_the_path_under_the_root(tmp_path):
    # The path as found under the root (links followed, not resolved), which
    # is the path the preprocessing brick records for the same tree.
    root = _linked_tree(tmp_path)

    results = run_tree(root, config=_grid_config(tmp_path / "out"), combine_metadata=True)

    by_leaf = {
        leaf.relative_folder: sorted({patch.source_relative_path for patch in leaf.result.patches})
        for leaf in results
    }
    assert by_leaf == {
        "control/2026_01_01": ["control/2026_01_01/a.tif", "control/2026_01_01/b.tif"],
        "treated/2026_01_01": ["treated/2026_01_01/c.tif"],
    }
    _, rows = _read_csv(tmp_path / "out" / "patches.csv")
    assert {(row["condition"], row["image_file"]) for row in rows} == {
        ("control", "a.tif"), ("control", "b.tif"), ("treated", "c.tif"),
    }
    assert all((tmp_path / "out" / row["patch_file"]).exists() for row in rows)

    # The pixels are the linked files' own.
    config = _grid_config()
    config.common.extract_arrays = True
    for leaf in run_tree(root, config=config):
        for patch, array in zip(leaf.result.patches, leaf.result.patch_arrays):
            assert np.all(array == {"a.tif": 1.0, "b.tif": 2.0, "c.tif": 3.0}[patch.image_file])


def test_folder_of_links_uses_the_file_names(tmp_path):
    # The folder is the experiment here, so its links' targets are in its own hidden folder.
    folder = tmp_path / "plate"
    for name, value in (("a.tif", 1.0), ("b.tif", 2.0)):
        _write_image(folder / ".raw" / name, value=value)
        (folder / name).symlink_to(folder / ".raw" / name)
    result = run_folder(folder, config=_grid_config())
    assert {patch.source_relative_path for patch in result.patches} == {"a.tif", "b.tif"}


def test_a_broken_image_link_is_refused_not_skipped(tmp_path):
    root = _linked_tree(tmp_path)
    (root / "control" / "2026_01_01" / "lost.tif").symlink_to(root / ".raw" / "missing.tif")
    with pytest.raises(AssertionError, match="lost.tif"):  # the preprocessing run refuses it (CP-2a)
        preprocess(root)


def test_an_image_link_out_of_the_experiment_is_refused(tmp_path):
    # Preprocessing v0.4.0rc4: a link whose target is outside the experiment folder is
    # never followed (link_outside_folder), so the run that CellPatcher needs is refused.
    root = _linked_tree(tmp_path)
    _write_image(tmp_path / "elsewhere" / "far.tif", value=4.0)
    (root / "control" / "2026_01_01" / "far.tif").symlink_to(tmp_path / "elsewhere" / "far.tif")
    with pytest.raises(AssertionError, match=r"(?s)leads outside it.*control/2026_01_01/far\.tif ->"):
        preprocess(root)


def test_a_file_run_refuses_a_link_out_added_after_the_run(tmp_path):
    # RunInputs (preprocessing v0.4.0rc4) refuses a run whose experiment gained a link out of
    # it, and CellPatcher stops with the brick's reason, never patching around it.
    from cellpatcher.orchestration import run_patching_condition_repeat_tree
    from cellpatcher.statistics import PreprocessingCheckError

    root = _linked_tree(tmp_path)
    config = _grid_config()
    config.common.preprocessing_run = str(preprocess(root))
    _write_image(tmp_path / "elsewhere" / "far.tif", value=4.0)
    (root / "control" / "2026_01_01" / "far.tif").symlink_to(tmp_path / "elsewhere" / "far.tif")
    with pytest.raises(PreprocessingCheckError, match=r"control/2026_01_01/far\.tif ->") as refused:
        run_patching_condition_repeat_tree(root, config=config)
    passed_on(refused, "RUN_FOLDER_LAYOUT", ())  # Spec ADR 0007: the folder rules refuse the layout
