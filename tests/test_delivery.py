"""Delivery modes give identical arrays (docs/normalization_contract.md §12).

The same configuration is delivered as eager arrays, normalized files, raw
files normalized on load, the lazy NumPy iterator (from arrays and from file
paths) and the torch datasets; the arrays must agree.
"""

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from cellpatcher import (
    iter_exported_patches,
    iter_run_patch_arrays,
    patch_array,
)
from cellpatcher.config import CellPatcherConfig, GridConfig, NormalizationConfig
from cellpatcher.io import list_supported_files
from cellpatcher.orchestration import run_patching_condition_repeat_tree
from tests.helpers import run_described

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("morphobricks_preprocessing") is None, reason="needs morphobricks-preprocessing (a core dependency)"
    ),
    pytest.mark.filterwarnings("ignore::cellpatcher.normalization.NormalizationWarning"),
]

IMAGES = ("control/bio1/a.tif", "control/bio1/b.tif", "treated/bio1/c.tif")


def _write_tiff(path, data, axes):
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, data, imagej=True, metadata={"axes": axes})


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    import morphobricks_preprocessing as mbp

    base = tmp_path_factory.mktemp("delivery")
    root, masks = base / "experiment", base / "masks"
    rng = np.random.default_rng(0)
    for index, path in enumerate(IMAGES):
        stack = rng.integers(0, 200, (2, 2, 24, 24), dtype=np.uint8)  # T, C, Y, X
        stack[:, 1] += 40
        _write_tiff(root / path, stack, "TCYX")
        labels = np.zeros((2, 24, 24), dtype=np.uint16)
        labels[0, 3:9, 3:11] = 1
        labels[1, 12:20, 10:17] = 2 + index
        _write_tiff(masks / "cells" / path, labels, "TYX")  # preprocessing layout: <mask type>/<image path>
    result = run_described(
        root, mbp.AxisMapping("TCYX", "TCYX"), output_folder=base / "preprocessing", masks_folder=masks
    )
    assert result.written
    return root, masks, result.csv_path


def _grid_config(csv_path):
    config = CellPatcherConfig(mode="grid", grid=GridConfig(tile_size=8))
    config.common.image_axes, config.common.t_policy = "TCYX", "all"
    config.normalization = NormalizationConfig(enabled=True, plane_histograms=str(csv_path), method="percentile")
    return config


def _cell_config(csv_path):
    config = CellPatcherConfig(mode="cell")
    config.cell.patch_size, config.cell.exclude_border = 10, False
    config.common.image_axes, config.common.mask_axes, config.common.t_policy = "TCYX", "TYX", "all"
    config.extraction.apply_mask, config.extraction.mask_fill_value = True, float("nan")
    config.extraction.output_size, config.extraction.split_channels = 6, True
    config.normalization = NormalizationConfig(enabled=True, plane_histograms=str(csv_path), method="zscore")
    return config


def _selected_channel_config(csv_path):
    config = _cell_config(csv_path)
    config.extraction.split_channels = ["C1"]  # one channel of two, by its ID in the test description (C5, CP-3)
    return config


def _clipped(make, clip):
    def config(csv_path):
        config = make(csv_path)
        config.normalization.clip = clip
        return config

    return config


CONFIGS = {
    "grid": _grid_config,
    "cell, masked, resized, split": _cell_config,
    "cell, masked, resized, channel 1 selected": _selected_channel_config,
    "grid, clipped": _clipped(_grid_config, (0.2, 0.8)),
    "cell, masked, resized, split, clipped": _clipped(_cell_config, (-1.0, 1.0)),
}


def _file_run(config):
    # A file run reads through the preprocessing run, in the roles it recorded (CP-2a); the
    # axes of *config* stay set for the lazy delivery from arrays below.
    config = copy.deepcopy(config)
    config.common.image_axes = config.common.mask_axes = "YX"
    config.common.preprocessing_run = str(Path(config.normalization.plane_histograms).parent)
    return config


def _run(root, masks, config, **options):
    return run_patching_condition_repeat_tree(
        root, config=_file_run(config), mask_root_path=masks if config.mode == "cell" else None, **options
    )


def _eager(root, masks, config):
    config = copy.deepcopy(config)
    config.common.extract_arrays = True
    arrays = {}
    for leaf in _run(root, masks, config):
        for patch, array in zip(leaf.result.patches, leaf.result.patch_arrays):
            arrays[(patch.source_relative_path, patch.patch_id)] = array
    return arrays


def _exported(root, masks, config, out, export_values):
    config = copy.deepcopy(config)
    config.export.enabled, config.common.output_dir = True, str(out)
    config.normalization.export_values = export_values
    _run(root, masks, config, combine_metadata=True)
    return {(row["source_relative_path"], row["patch_id"]): array for row, array in iter_exported_patches(out / "patches.csv")}


def _same(actual, expected, *, exact=True):
    assert actual.keys() == expected.keys()
    for key, array in expected.items():
        assert actual[key].dtype == np.float32 and actual[key].shape == array.shape, key
        if exact:
            np.testing.assert_array_equal(actual[key], array, err_msg=str(key))
        else:
            np.testing.assert_allclose(actual[key], array, rtol=1e-5, atol=1e-5, err_msg=str(key))


@pytest.mark.parametrize("name", CONFIGS)
def test_files_raw_files_and_the_lazy_iterator_equal_eager_delivery(experiment, tmp_path, name):
    root, masks, csv_path = experiment
    config = CONFIGS[name](csv_path)
    eager = _eager(root, masks, config)
    assert eager and all(array.dtype == np.float32 for array in eager.values())

    _same(_exported(root, masks, config, tmp_path / "normalized", "normalized"), eager)
    # Raw files of masked/resized patches are float32 raw values (owner decision): equal up to rounding.
    _same(_exported(root, masks, config, tmp_path / "raw", "raw"), eager, exact=name.startswith("grid"))
    clip = config.normalization.clip
    if clip is not None:
        finite = [array[np.isfinite(array)] for array in eager.values()]  # NaN mask fill aside
        assert all(values.min() >= clip[0] and values.max() <= clip[1] for values in finite)

    lazy_from_run, lazy_from_arrays = {}, {}
    leaves = _run(root, masks, config)
    file_config = _file_run(config)
    for patch, array in iter_run_patch_arrays([p for leaf in leaves for p in leaf.result.patches], file_config):
        lazy_from_run[(patch.source_relative_path, patch.patch_id)] = array
    for leaf in leaves:
        image_paths = list_supported_files(leaf.image_folder)
        mask_paths = list_supported_files(masks / "cells" / leaf.relative_folder) if config.mode == "cell" else None
        images = [tifffile.imread(path) for path in image_paths]  # stored TCYX, the in-memory config's axes
        mask_arrays = [tifffile.imread(path) for path in mask_paths] if mask_paths else None  # stored ZYX
        for patch in leaf.result.patches:
            mask = mask_arrays[int(patch.image_id[-4:])] if mask_arrays else None
            lazy_from_arrays[(patch.source_relative_path, patch.patch_id)] = patch_array(
                patch, images[int(patch.image_id[-4:])], config, mask=mask
            )
    _same(lazy_from_run, eager)
    _same(lazy_from_arrays, eager)


def test_raw_files_keep_the_source_dtype_when_only_cropped(experiment, tmp_path):
    import tifffile

    root, masks, csv_path = experiment
    config = _grid_config(csv_path)
    config.export.enabled, config.common.output_dir = True, str(tmp_path / "out")
    config.normalization.export_values = "raw"
    (leaf, *_) = _run(root, masks, config)
    patch = leaf.result.patches[0]
    stored = tifffile.imread(tmp_path / "out" / leaf.relative_folder / patch.patch_file)
    source = tifffile.imread(root / patch.source_relative_path)
    assert stored.dtype == np.uint8
    np.testing.assert_array_equal(stored, source[patch.t, :, patch.y0:patch.y1, patch.x0:patch.x1])
    saved = json.loads((tmp_path / "out" / leaf.relative_folder / "run_config.json").read_text(encoding="utf-8"))
    assert saved["normalization"]["export_values"] == "raw"


def test_eager_delivery_stops_above_the_memory_limit(experiment, tmp_path):
    root, masks, csv_path = experiment
    config = _grid_config(csv_path)
    config.common.extract_arrays = True
    config.normalization.memory_limit = 4096
    with pytest.raises(ValueError, match="iter_patch_arrays"):
        _run(root, masks, config)

    # Export only: arrays are written to files, not kept, so the limit does not apply.
    config.common.extract_arrays = False
    config.export.enabled, config.common.output_dir = True, str(tmp_path / "out")
    assert _run(root, masks, config)


def test_delivery_settings_are_validated():
    with pytest.raises(ValueError, match="export_values must be one of"):
        NormalizationConfig(export_values="both")
    with pytest.raises(ValueError, match="memory_limit must be an integer >= 1"):
        NormalizationConfig(memory_limit=0)


# ---------------------------------------------------------------------------
# Torch adapters (skipped without torch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CONFIGS)
def test_torch_datasets_give_the_same_arrays(experiment, tmp_path, name):
    pytest.importorskip("torch")
    from cellpatcher.torch_dataset import (
        ExportedPatchTorchDataset,
        PatchTensorConfig,
        PatchTorchDataset,
    )

    root, masks, csv_path = experiment
    config = CONFIGS[name](csv_path)
    eager = _eager(root, masks, config)
    tensors = PatchTensorConfig(channel_policy="keep", dtype_policy="keep", scale_policy="none", return_metadata=True)

    from_images = {}
    for leaf in _run(root, masks, config):
        images = [tifffile.imread(p) for p in list_supported_files(leaf.image_folder)]  # stored TCYX
        mask_list = (
            [tifffile.imread(p) for p in list_supported_files(masks / "cells" / leaf.relative_folder)]  # stored ZYX
            if config.mode == "cell" else None
        )
        dataset = PatchTorchDataset(images, leaf.result.patches, masks=mask_list, config=config, tensor_config=tensors)
        for item in dataset:
            from_images[(item["patch"]["source_relative_path"], item["patch_id"])] = item["image"].numpy()
    # The tensors are channel-first; compare channel-first views of the eager arrays.
    _same({k: v.reshape(eager[k].shape) for k, v in from_images.items()}, eager)

    out = tmp_path / "raw"
    _exported(root, masks, config, out, "raw")
    axes = "YX" if config.extraction.split_channels else "CYX"  # the exported patches' axes
    files = ExportedPatchTorchDataset(out / "patches.csv", axes=axes, tensor_config=tensors)
    from_files = {(item["patch"]["source_relative_path"], item["patch_id"]): item["image"].numpy() for item in files}
    _same({k: v.reshape(eager[k].shape) for k, v in from_files.items()}, eager, exact=(name == "grid"))


def test_a_row_is_read_at_the_scope_its_run_recorded():
    # Normalization v0.3.3 (#37) refuses a row whose scope differs from the settings', and every row of
    # a removed scope (N29); since the compatibility sweep (CP-10) CellPatcher no longer reads those as
    # image-scope rows.
    from cellpatcher.normalization import parameters_from_row

    row = {"patch_id": "p", "normalization_method": "min-max", "normalization_scope": "condition",
           "normalization_group": "control", "normalization_exact": "true",
           "normalization_parameters_version": "2", "Normalization_Offset_DNA": "1.5", "Normalization_Scale_DNA": "3.0"}
    for scope in ("condition", "technical_repeat"):
        with pytest.raises(ValueError, match=f"Scope '{scope}' does not exist"):
            parameters_from_row(row, {"method": "minmax", "scope": scope})
    with pytest.raises(ValueError, match="normalization_scope"):
        parameters_from_row(row, {"method": "minmax", "scope": "image"})
    image_row = {**row, "normalization_scope": "image", "normalization_group": "a.tif"}
    assert parameters_from_row(image_row, {"method": "minmax", "scope": "image"}).group == "a.tif"
    with pytest.raises(ValueError, match="normalization_scope"):
        parameters_from_row(image_row, {"method": "minmax", "scope": "biological_repeat"})
    # A record without a scope was written when the default was "image", read as "fov" (normalization v0.9.0).
    assert parameters_from_row(image_row, {"method": "minmax"}).scope == "fov"




# ---------------------------------------------------------------------------
# The rows' run_config.json is checked before delivery (issue #141)
# ---------------------------------------------------------------------------


def _raw_export(experiment, out):
    root, masks, csv_path = experiment
    config = _grid_config(csv_path)
    eager = _eager(root, masks, config)
    config.export.enabled, config.common.output_dir = True, str(out)
    config.normalization.export_values = "raw"
    _run(root, masks, config, combine_metadata=True)
    return eager


def _rewrite_rows(csv_file, change):
    import csv

    with csv_file.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header, rows = reader.fieldnames, list(reader)
    for index, row in enumerate(rows):
        change(index, row)
    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def _no_pixel_read(monkeypatch):
    import cellpatcher.delivery as delivery

    def no_read(*args, **kwargs):
        raise AssertionError("a patch file was read before the config association was checked")

    monkeypatch.setattr(delivery, "read_array", no_read)
    if importlib.util.find_spec("torch") is not None:
        import cellpatcher.torch_dataset as torch_dataset

        monkeypatch.setattr(torch_dataset, "_load_exported_patch", no_read)


def _refused_by_every_reader(csv_file, match):
    from cellpatcher.export import PatchTableError

    with pytest.raises(PatchTableError, match=match):
        iter_exported_patches(csv_file)  # refused when called, before the first patch is asked for
    if importlib.util.find_spec("torch") is not None:
        from cellpatcher.torch_dataset import ExportedPatchTorchDataset, PatchTensorConfig

        with pytest.raises(PatchTableError, match=match):
            ExportedPatchTorchDataset(csv_file, axes="CYX", tensor_config=PatchTensorConfig(scale_policy="none"))


def test_a_valid_raw_export_is_delivered_normalized(experiment, tmp_path):
    out = tmp_path / "raw"
    eager = _raw_export(experiment, out)
    rows = iter_exported_patches(out / "patches.csv")
    delivered = {(row["source_relative_path"], row["patch_id"]): array for row, array in rows}
    _same(delivered, eager)
    # The files hold raw values: delivering them as stored would differ from the normalized arrays.
    stored = {
        (row["source_relative_path"], row["patch_id"]): tifffile.imread(out / row["patch_file"])
        for row, _ in iter_exported_patches(out / "patches.csv")
    }
    assert all(stored[key].dtype == np.uint8 and not np.allclose(stored[key], eager[key]) for key in eager)


def test_a_removed_run_config_is_refused(experiment, tmp_path, monkeypatch):
    out = tmp_path / "raw"
    _raw_export(experiment, out)
    (out / "run_config.json").unlink()
    _no_pixel_read(monkeypatch)
    _refused_by_every_reader(out / "patches.csv", "run_config.json does not exist.*not delivered")


def test_rows_naming_several_config_files_are_refused(experiment, tmp_path, monkeypatch):
    out = tmp_path / "raw"
    _raw_export(experiment, out)
    (out / "other.json").write_text((out / "run_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    _rewrite_rows(out / "patches.csv", lambda index, row: row.update(config_file="other.json") if index % 2 else None)
    _no_pixel_read(monkeypatch)
    _refused_by_every_reader(out / "patches.csv", "several config files")


def test_rows_of_which_only_some_name_the_config_file_are_refused(experiment, tmp_path, monkeypatch):
    out = tmp_path / "raw"
    _raw_export(experiment, out)
    _rewrite_rows(out / "patches.csv", lambda index, row: row.update(config_file="") if index % 2 else None)
    _no_pixel_read(monkeypatch)
    _refused_by_every_reader(out / "patches.csv", "only some rows name a config_file")


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{", "cannot be read as JSON"),
        ("[]", "holds a list, not the JSON object"),
        ('{"run_config_version": 1}', "run_config_version 1"),
        ("{}", "has no run_config_version"),
    ],
)
def test_a_malformed_or_unsupported_run_config_is_refused(experiment, tmp_path, monkeypatch, content, match):
    out = tmp_path / "raw"
    _raw_export(experiment, out)
    (out / "run_config.json").write_text(content, encoding="utf-8")
    _no_pixel_read(monkeypatch)
    _refused_by_every_reader(out / "patches.csv", match)


def test_normalization_parameters_without_a_config_file_are_refused(experiment, tmp_path, monkeypatch):
    out = tmp_path / "raw"
    _raw_export(experiment, out)
    _rewrite_rows(out / "patches.csv", lambda index, row: row.update(config_file=""))
    _no_pixel_read(monkeypatch)
    _refused_by_every_reader(out / "patches.csv", "normalization parameters but name no config_file")


def test_a_table_without_config_or_parameters_is_delivered_as_stored(experiment, tmp_path):
    # The one supported no-config case, as read_patch_table reads it: nothing says the files hold raw values.
    out = tmp_path / "raw"
    _raw_export(experiment, out)

    def strip(index, row):
        row["config_file"] = ""
        for name in row:
            if name.startswith("Normalization_"):
                row[name] = ""

    _rewrite_rows(out / "patches.csv", strip)
    for row, array in iter_exported_patches(out / "patches.csv"):
        np.testing.assert_array_equal(array, tifffile.imread(out / row["patch_file"]))


def test_one_row_naming_a_config_file_is_refused_without_its_run_config(experiment, tmp_path, monkeypatch):
    import csv

    from cellpatcher import load_exported_patch

    out = tmp_path / "raw"
    _raw_export(experiment, out)
    with (out / "patches.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    _no_pixel_read(monkeypatch)
    with pytest.raises(ValueError, match="names the config file 'run_config.json', but no run config was given"):
        load_exported_patch(row, root_dir=out)


def test_the_torch_dataset_refuses_a_removed_config_and_delivers_a_valid_one(experiment, tmp_path):
    pytest.importorskip("torch")
    from cellpatcher.export import PatchTableError
    from cellpatcher.torch_dataset import ExportedPatchTorchDataset, PatchTensorConfig

    out = tmp_path / "raw"
    eager = _raw_export(experiment, out)
    tensors = PatchTensorConfig(channel_policy="keep", dtype_policy="keep", scale_policy="none", return_metadata=True)
    files = ExportedPatchTorchDataset(out / "patches.csv", axes="CYX", tensor_config=tensors)
    delivered = {(item["patch"]["source_relative_path"], item["patch_id"]): item["image"].numpy() for item in files}
    _same(delivered, eager)
    (out / "run_config.json").unlink()
    with pytest.raises(PatchTableError, match="does not exist"):
        ExportedPatchTorchDataset(out / "patches.csv", axes="CYX", tensor_config=tensors)
