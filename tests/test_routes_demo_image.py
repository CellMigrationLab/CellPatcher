"""The routes give bit-identical patches on the repository's demo image (one route, AGENTS.md §2).

The demo pair in ``tests/fixtures`` (a 1024 x 1024 image and its 10-object instance mask) is
preprocessed once, then patched with the same settings through every route:

- the file run the others end in, from a config built by hand (``patch_run``);
- Python, ``cellpatcher.run_folder`` with the settings loaded and changed (``load_settings``,
  ``update_settings``);
- the command line, ``cellpatcher settings -o FILE`` then ``cellpatcher run --settings FILE --set ...``;
- the notebook, ``CellPatcherNotebook`` driven headlessly, its widgets set to the same settings;
- Python in memory, ``run_patching(settings=...)`` on the arrays read from the files.

The file routes write the same patch files, ``patches.csv``, ``images.csv`` and ``positions.csv``
byte for byte, and the same ``run_config.json`` but for the output folder it names (the run-folder routes
in full, the fit record included; the hand-built file run records none). The comparison is typed: tables
cell by cell as text, records as values, with the declared volatile keys, timestamps and run roots masked,
not a byte comparison of every file. The in-memory
route gives the same patch arrays as the exported files, patch by patch.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

from cellpatcher import CellPatcherConfig, load_settings, read_patch_table, run_folder, update_settings
from cellpatcher.cli import main
from cellpatcher.orchestration import patch_run
from cellpatcher.settings import config_from_settings
from tests.fixtures.helpers import REAL_TIFF_IMAGE_PATH, REAL_TIFF_LABELS_PATH
from tests.helpers import preprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "gates"))
from equivalence import Volatile, assert_routes_identical, read_output, value_differences  # noqa: E402  (the Spec's, vendored in tools/gates)

IMAGE = "ctrl/rep1/demo.tif"
ENTRY_ONLY = {"morphobricks_entry.json", "settings_used.toml"}
"""Written only by the run-folder routes (the entry's record and settings, Spec ADR 0007)."""

# Every case keeps the objects touching the border: only 2 of the demo's 10 objects are interior.
CASES = {
    "cell_fixed": ("cell", {"cell": {"patch_size": 96, "min_area": 5}, "common": {"keep_border_objects": True}}),
    "cell_auto": ("cell", {"cell": {"patch_size": "auto", "min_area": 5}, "common": {"keep_border_objects": True}}),
    "cell_mask_resize_normalized": ("cell", {
        "cell": {"patch_size": 64, "min_area": 5, "center_on": "centroid",
                 "apply_mask": True},
        "common": {"keep_border_objects": True, "extraction": {"output_size": 32},
                   "normalization": {"enabled": True, "scope": "fov"}},
    }),
    "cell_mask_resize_normalized_bbox_center": ("cell", {  # as the case above, on the notebook's own strategy
        "cell": {"patch_size": 64, "min_area": 5, "center_on": "bbox_center",
                 "apply_mask": True},
        "common": {"keep_border_objects": True, "extraction": {"output_size": 32},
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
    """Return the settings of a case: every default, then the mode and the changes."""
    changes = json.loads(json.dumps(changes))
    if mode in ("cell", "random"):
        changes.setdefault("common", {})["matching"] = {"mask_type": "cells"}
    return update_settings(load_settings(), {**changes, "common": {**changes.get("common", {}), "mode": mode}})


def _set_arguments(changes, mode):
    """Return the ``--set KEY=VALUE`` arguments of a case (each leaf of the changes, by its path)."""
    found = ["--set", f"common.mode={json.dumps(mode)}"]

    def walk(prefix, value):
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}.{key}" if prefix else key, inner)
        else:
            found.extend(["--set", f"{prefix}={json.dumps(value)}"])

    walk("", changes)
    if mode in ("cell", "random"):
        found.extend(["--set", 'common.matching.mask_type="cells"'])
    return found


def _tree_config(settings, demo, output, fitted=None):
    """Return the ``CellPatcherConfig`` of the settings for the file run, by hand (not through the entry)."""
    config = config_from_settings(settings)
    if fitted is not None:
        config.cell.patch_size = fitted
    config.common.preprocessing_run, config.common.output_dir = str(demo), str(output)
    config.export.enabled = True
    return config


def _fitted(demo, settings):
    """Return the run's fitted crop extent of the cell case's objects (what ``"auto"`` cuts at)."""
    from morphobricks_preprocessing.run_inputs import RunInputs

    from cellpatcher.object_extent import fit_max_object_extent

    cell = settings["cell"]
    fit = fit_max_object_extent(
        RunInputs.open(demo), ["cells"], keep_border_objects=settings["common"]["keep_border_objects"],
        min_area=cell["min_area"], max_area=cell.get("max_area"),
    )
    return fit["cells"].extent


def _notebook(demo, mode, settings, output):
    """Export through the notebook, its widgets set to *settings*; return the output folder.

    None for settings the notebook does not offer (the case is checked on the other routes). Without
    the notebook extra (ipywidgets) the test is skipped, so that the gates' ``--test-report`` counts it;
    the job that installs every extra (torch) runs it.
    """
    if mode == "cell" and settings["cell"].get("center_on", "bbox_center") != "bbox_center":
        return None  # the notebook offers no center_on: bbox_center, the default, only
    if importlib.util.find_spec("ipywidgets") is None:
        pytest.skip("notebook extra not installed")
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
        form.cell.keep_border.value = common["keep_border_objects"]
        form.cell.min_area.value = cell["min_area"]
        form.cell.apply_mask.value = cell.get("apply_mask", False)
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


def _entry_record(folder):
    """Return the folder's ``morphobricks_entry.json`` as the shared reader gives it (volatile keys masked, the
    folder's run root replaced), but for the hash of ``run_config.json`` in its ``outputs``.

    That file names its own output folder, so its hash differs between any two folders. Before it is left
    out of the comparison, the hash is checked against the folder's own ``run_config.json``: present, and
    the file's SHA-256 (a missing or wrong hash fails). The file's content is compared across the entry
    routes in full (``_run_config``). Every other output hash is kept.
    """
    from morphobricks_preprocessing.entry_record import check_entry_record, file_sha256

    own = json.loads((folder / "morphobricks_entry.json").read_text(encoding="utf-8"))["outputs"]
    assert "run_config.json" in own, f"{folder.name}: the record has no run_config.json hash"
    assert own["run_config.json"] == file_sha256(folder / "run_config.json"), folder.name
    check_entry_record(folder / "morphobricks_entry.json")  # the shared validator of the record
    record = read_output(folder, Volatile())["morphobricks_entry.json"]
    record["outputs"] = {name: digest for name, digest in record["outputs"].items() if name != "run_config.json"}
    return record


def _run_config(folder):
    """Return the folder's whole ``run_config.json``, the output folder (a run root) replaced; nothing is left out."""
    return read_output(folder, Volatile())["run_config.json"]


def _run_config_differences(first, second, name):
    """``run_config.json`` equal, but that the hand-built file run (which fits outside the run) records no
    ``"auto"`` size's fit record: ``patch_size_fit`` is left out only where one side lacks it (a side that
    has it on both is compared in full); the output folder is a run root the shared reader replaces."""
    keys = {"patch_size_fit"} if ("patch_size_fit" in first) != ("patch_size_fit" in second) else set()
    return value_differences(*({k: v for k, v in data.items() if k not in keys} for data in (first, second)), name)


@pytest.mark.parametrize("case", list(CASES))
def test_every_route_gives_bit_identical_patches_on_the_demo_image(demo_run, tmp_path, case):
    root, demo = demo_run
    mode, changes = CASES[case]
    settings = _settings(mode, changes)
    fitted = _fitted(demo, settings) if mode == "cell" and settings["cell"]["patch_size"] == "auto" else None

    tree = tmp_path / "tree"  # the file run, from a config built by hand
    patch_run(
        root / "experiment", config=_tree_config(settings, demo, tree, fitted)
    )
    entry = run_folder(demo, tmp_path / "run_folder", settings=settings).output  # Python: the entry
    file = tmp_path / "cellpatcher.toml"
    cli = tmp_path / "cli"  # the command line: write the settings file, then run it with the changes
    assert main(["settings", "-o", str(file)]) == 0
    arguments = ["run", str(demo), "--settings", str(file), "--output", str(cli), *_set_arguments(changes, mode)]
    assert main(arguments) == 0
    try:
        notebook, notebook_skipped = _notebook(demo, mode, settings, tmp_path / "notebook"), False
    except pytest.skip.Exception:
        # A skip in the helper would end the case before the other routes are compared: note it and
        # skip at the end instead.
        notebook, notebook_skipped = None, True

    assert any(p.suffix == ".tif" for p in tree.rglob("*")), "no patch exported"
    routes = {name: folder for name, folder in (("python", entry), ("cli", cli), ("notebook", notebook))
              if folder is not None}
    # The file run writes no entry record: those files are compared among the entry routes below.
    every_file = Volatile(files=["morphobricks_entry.json", "settings_used.toml"])
    assert_routes_identical(
        {"tree": read_output(tree, every_file), **{name: read_output(f, every_file) for name, f in routes.items()}},
        compare={"run_config.json": _run_config_differences},
    )
    for folder in routes.values():
        assert {p.name for p in folder.iterdir()} >= ENTRY_ONLY, folder.name
    # the entry routes record the same settings, byte for byte
    assert_routes_identical({name: {"settings_used.toml": (f / "settings_used.toml").read_bytes()}
                             for name, f in routes.items()})
    # and the same entry record, through the shared reader (default volatile keys, each route's own
    # run root replaced)
    assert_routes_identical({name: {"morphobricks_entry.json": _entry_record(f)} for name, f in routes.items()})

    # the whole run_config.json, the fit record included, is the same on every entry route
    assert_routes_identical({name: {"run_config.json": _run_config(f)} for name, f in routes.items()})
    for name, folder in routes.items():
        recorded = _run_config(folder).get("patch_size_fit")
        if fitted is None:
            assert recorded is None, name
        else:  # an "auto" size: the fit the run cut at is recorded, and is the run's fitted extent
            assert recorded is not None and recorded["setting"] == "auto", name
            assert _run_config(folder)["cell"]["patch_size"] == fitted, name

    _check_in_memory(settings, tree, fitted)
    if notebook_skipped:
        pytest.skip("notebook extra not installed")  # every other route of the case was checked above


def _check_in_memory(settings, tree, fitted):
    """``run_patching(settings=...)`` on the arrays read from the files: the exported files' arrays."""
    if settings["common"]["normalization"]["enabled"] and settings["common"]["normalization"]["scope"] != "patch":
        return  # a table scope reads the run's statistics: in memory there is no run (only the patch scope)
    mode = settings["common"]["mode"]
    changes = {"common": {"matching": {"mask_type": None}}}  # in memory the mask is given, not chosen by type
    if fitted is not None:
        changes["cell"] = {"patch_size": fitted}
    if mode == "random":
        changes["random"] = {"min_mask_fraction": None}
    image, labels = tifffile.imread(REAL_TIFF_IMAGE_PATH), tifffile.imread(REAL_TIFF_LABELS_PATH)
    metadata = [{"position_id": "demo", "image_file": "demo.tif", "condition": "ctrl", "biological_repeat": "rep1"}]
    masks = [labels] if mode in {"cell", "random"} else None
    if mode == "cell":
        metadata[0]["object_set"] = "cells"  # a file run's is the mask ID its description binds
    result = run_patching(
        images=[image], masks=masks, settings=update_settings(settings, changes), image_metadata=metadata
    )
    exported, _ = read_patch_table(tree / "patches.csv")
    by_place = {(p.label_id, p.y0, p.y1, p.x0, p.x1): p for p in exported}
    assert len(result.patches) == len(exported) > 0
    for patch, array in zip(result.patches, result.patch_arrays, strict=True):
        twin = by_place[(patch.label_id, patch.y0, patch.y1, patch.x0, patch.x1)]
        assert patch.patch_id == twin.patch_id
        stored = tifffile.imread(tree / twin.patch_file)
        assert stored.dtype == array.dtype and np.array_equal(stored, np.asarray(array).reshape(stored.shape))


def run_patching(**arguments):
    """``cellpatcher.run_patching`` (imported here: the module's name is also this test's subject)."""
    from cellpatcher import run_patching as patching

    return patching(**arguments)


def test_the_demo_cases_cover_every_patch_mode():
    assert {mode for mode, _ in CASES.values()} == {"cell", "grid", "random", "whole_fov"}
    assert CellPatcherConfig().mode in {mode for mode, _ in CASES.values()}
