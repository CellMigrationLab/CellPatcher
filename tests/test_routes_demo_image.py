"""The routes give bit-identical patches on the repository's demo image (one route, AGENTS.md §2).

The demo pair in ``tests/fixtures`` (a 1024 x 1024 image and its 10-object instance mask) is
preprocessed once, then patched with the same settings through every route:

- Python, ``run_patching_condition_repeat_tree`` on the run (the file run the others end in);
- Python, ``cellpatcher.run_folder`` with the settings as a mapping;
- the command line, ``cellpatcher run`` with the same settings as a file;
- the notebook, ``CellPatcherNotebook`` driven headlessly, its widgets set to the same settings;
- Python in memory, ``run_patching`` on the arrays read from the files.

The file routes write the same patch files, ``patches.csv``, ``images.csv`` and ``positions.csv``
byte for byte, and the same ``run_config.json`` but for the output folder it names. The in-memory
route gives the same patch arrays as the exported files, patch by patch.
"""

from __future__ import annotations

import filecmp
import json
import shutil

import numpy as np
import pytest
import tifffile

from cellpatcher import CellPatcherConfig, read_patch_table, run_folder, run_patching_condition_repeat_tree
from cellpatcher.cli import main
from cellpatcher.settings import config_from_settings
from tests.fixtures.helpers import REAL_TIFF_IMAGE_PATH, REAL_TIFF_LABELS_PATH
from tests.helpers import preprocess

IMAGE = "ctrl/rep1/demo.tif"
ENTRY_ONLY = {"morphobricks_entry.json", "settings_used.toml"}
"""Written only by the run-folder routes (the entry's record and settings, Spec ADR 0007)."""

# Every case keeps the objects touching the border: only 2 of the demo's 10 objects are interior.
CASES = {
    "cell_fixed": ("cell", {"cell": {"patch_size": 96, "keep_border_objects": True, "min_area": 5}}),
    "cell_auto": ("cell", {"cell": {"patch_size": "auto", "keep_border_objects": True, "min_area": 5}}),
    "cell_mask_resize_normalized": ("cell", {
        "cell": {"patch_size": 64, "keep_border_objects": True, "min_area": 5, "center_on": "centroid"},
        "common": {"extraction": {"apply_mask": True, "output_size": 32},
                   "normalization": {"enabled": True, "scope": "fov"}},
    }),
    "grid_normalized": ("grid", {
        "grid": {"tile_size": 128},
        "common": {"normalization": {"enabled": True, "scope": "biological_repeat"}},
    }),
    "random_in_masks": ("random", {"random": {"patch_size": 64, "n_patches": 25, "seed": 3}}),
    "whole_fov": ("whole_fov", {}),
}


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    """The demo pair as an experiment with its masks folder, preprocessed (a described run)."""
    root = tmp_path_factory.mktemp("demo")
    (root / "experiment" / "ctrl" / "rep1").mkdir(parents=True)
    (root / "masks" / "cells" / "ctrl" / "rep1").mkdir(parents=True)
    shutil.copyfile(REAL_TIFF_IMAGE_PATH, root / "experiment" / IMAGE)
    shutil.copyfile(REAL_TIFF_LABELS_PATH, root / "masks" / "cells" / IMAGE)
    output = preprocess(root / "experiment", masks=root / "masks", output=root / "run")
    return root, output


def _settings(mode, changes):
    """Return the run-folder settings of a case: the command line's settings file, then the changes."""
    import tomllib

    from morphobricks_preprocessing import settings_template

    from cellpatcher.entry import declaration
    from cellpatcher.settings import default_settings

    export = {**default_settings(mode)["common"]["export"], "enabled": True}
    data = tomllib.loads(settings_template(declaration(mode), None, {"common.export": export}))
    for section, values in changes.items():
        for key, value in values.items():
            current = data[section].get(key)
            data[section][key] = {**current, **value} if isinstance(current, dict) else value
    if mode == "cell" or mode == "random":
        data["common"]["matching"] = {"mask_type": "cells"}
    return data


def _tree_config(settings, mode, demo, output, fitted=None):
    """Return the ``CellPatcherConfig`` of the settings for the file run, by hand (not through the entry)."""
    sections = json.loads(json.dumps(settings))
    common = sections["common"]
    for key in [k for k, v in common.items() if isinstance(v, str) and v.startswith("<CHOOSE")]:
        del common[key]
    if mode == "cell":
        sections["cell"]["exclude_border"] = not sections["cell"].pop("keep_border_objects")
        if fitted is not None:
            sections["cell"]["patch_size"] = fitted
    config = config_from_settings(sections, mode)
    config.common.preprocessing_run, config.common.output_dir = str(demo), str(output)
    return config


def _fitted(demo, settings):
    """Return the run's fitted crop extent of the cell case's objects (what ``"auto"`` cuts at)."""
    from morphobricks_preprocessing.run_inputs import RunInputs

    from cellpatcher.object_extent import fit_max_object_extent

    cell = settings["cell"]
    fit = fit_max_object_extent(
        RunInputs.open(demo), ["cells"], keep_border_objects=cell["keep_border_objects"],
        min_area=cell["min_area"], max_area=cell.get("max_area"),
    )
    return fit["cells"].extent


def _notebook(demo, mode, settings, output):
    """Export through the notebook, its widgets set to *settings*; return the output folder.

    None for settings the notebook does not offer (the case is checked on the other routes).
    """
    from cellpatcher.notebook_ui import CellPatcherNotebook

    notebook = CellPatcherNotebook()
    notebook.run_folder.value = str(demo)
    assert notebook.check_run() is not None, notebook.run_message.value
    form, common = notebook.form, settings["common"]
    form.mode.value = mode
    form.mask_type.value = "cells"
    if mode == "cell":
        cell = settings["cell"]
        size = cell["patch_size"]
        form.cell.size.value = "auto" if size == "auto" else "fixed"
        form.cell.fixed.value = 64 if size == "auto" else size
        form.cell.exclude_border.value = not cell["keep_border_objects"]
        form.cell.min_area.value = cell["min_area"]
        form.cell.apply_mask.value = common["extraction"]["apply_mask"]
        if cell.get("center_on", "bbox_center") != "bbox_center":
            return None  # the notebook offers no center_on: bbox_center, the default, only
    if mode == "grid":
        form.grid_size.value = settings["grid"]["tile_size"]
    if mode == "random":
        random = settings["random"]
        form.random_size.value, form.random_count.value = random["patch_size"], random["n_patches"]
        form.random_seed.value, form.random_masks.value = random["seed"], True
    form.output_size.value = common["extraction"].get("output_size") or 0
    normalization = common["normalization"]
    form.normalization.enabled.value = normalization["enabled"]
    form.normalization.scope.value = normalization["scope"]
    notebook.output_folder.value = str(output)
    result = notebook.export()
    assert result is not None, notebook.export_message.value
    return result.output


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def _same_run_config(first, second):
    """``run_config.json`` equal but for the output folder and an ``"auto"`` size's fit record."""
    found = []
    for folder in (first, second):
        data = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
        data["common"].pop("output_dir")
        data.pop("patch_size_fit", None)
        found.append(data)
    return found[0] == found[1]


@pytest.mark.parametrize("case", list(CASES))
def test_every_route_gives_bit_identical_patches_on_the_demo_image(demo_run, tmp_path, case):
    root, demo = demo_run
    mode, changes = CASES[case]
    settings = _settings(mode, changes)
    fitted = _fitted(demo, settings) if mode == "cell" and settings["cell"]["patch_size"] == "auto" else None

    tree = tmp_path / "tree"  # Python: the file run, from a config built by hand
    run_patching_condition_repeat_tree(
        root / "experiment", config=_tree_config(settings, mode, demo, tree, fitted), combine_metadata=True
    )
    entry = run_folder(demo, tmp_path / "run_folder", settings=settings).output  # Python: the entry
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    cli = tmp_path / "cli"  # the command line
    assert main(["run", str(demo), "--settings", str(tmp_path / "settings.json"), "--output", str(cli)]) == 0
    notebook = _notebook(demo, mode, settings, tmp_path / "notebook")

    names = _files(tree)
    assert any(name.endswith(".tif") for name in names), "no patch exported"
    routes = [folder for folder in (entry, cli, notebook) if folder is not None]
    for folder in routes:
        assert set(_files(folder)) - ENTRY_ONLY == set(names), folder.name
        for name in names:
            if name != "run_config.json":
                assert filecmp.cmp(tree / name, folder / name, shallow=False), f"{folder.name}: {name}"
        assert _same_run_config(tree, folder), folder.name
    for folder in routes:  # the entry routes record the same settings
        assert (folder / "settings_used.toml").read_bytes() == (entry / "settings_used.toml").read_bytes()
        assert (folder / "morphobricks_entry.json").is_file()

    _check_in_memory(settings, mode, demo, tree, fitted)


def _check_in_memory(settings, mode, demo, tree, fitted):
    """``run_patching`` on the arrays read from the files: the same patch arrays as the exported files."""
    if settings["common"]["normalization"]["enabled"] and settings["common"]["normalization"]["scope"] != "patch":
        return  # a table scope reads the run's statistics: in memory there is no run (only the patch scope)
    config = _tree_config(settings, mode, demo, None, fitted)
    config.common.preprocessing_run, config.common.output_dir = None, None
    config.common.extract_arrays, config.export.enabled = True, False
    config.matching = type(config.matching)()  # in memory the mask is given, not chosen by type
    image, labels = tifffile.imread(REAL_TIFF_IMAGE_PATH), tifffile.imread(REAL_TIFF_LABELS_PATH)
    config.common.condition, config.common.biological_repeat = "ctrl", "rep1"  # in memory: the config's labels
    metadata = [{"position_id": "demo", "image_file": "demo.tif"}]
    masks = [labels] if mode in {"cell", "random"} else None
    if mode == "random":
        config.random.min_mask_fraction = None
    result = run_patching(images=[image], masks=masks, config=config, image_metadata=metadata)
    exported, _ = read_patch_table(tree / "patches.csv")
    by_place = {(p.label_id, p.y0, p.y1, p.x0, p.x1): p for p in exported}
    assert len(result.patches) == len(exported) > 0
    for patch, array in zip(result.patches, result.patch_arrays, strict=True):
        twin = by_place[(patch.label_id, patch.y0, patch.y1, patch.x0, patch.x1)]
        stored = tifffile.imread(tree / twin.patch_file)
        assert stored.dtype == array.dtype and np.array_equal(stored, np.asarray(array).reshape(stored.shape))


def run_patching(**arguments):
    """``cellpatcher.run_patching`` (imported here: the module's name is also this test's subject)."""
    from cellpatcher import run_patching as patching

    return patching(**arguments)


def test_the_demo_cases_cover_every_patch_mode():
    assert {mode for mode, _ in CASES.values()} == {"cell", "grid", "random", "whole_fov"}
    assert CellPatcherConfig().mode in {mode for mode, _ in CASES.values()}
