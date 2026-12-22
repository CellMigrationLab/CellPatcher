# Workflow, settings and installation

> See also: [Docs map](README.md) · [Entry guide](../usage.md) · [Quick start](quick_start.md) · [Config reference](configuration_reference.md)

This page holds the command-line workflow, the Python API at a glance, the settings file and the
installation from a clone. The entry guide, [How to use CellPatcher](../usage.md), patches a first run folder in Python.

## Start here

CellPatcher patches an experiment in three steps.

1. **Preprocess the experiment** with the
   [MorphoBricks preprocessing brick](https://github.com/CellMigrationLab/morphobricks-preprocessing):
   describe the experiment and publish its description in the preprocessing notebook, then run it.
   This gives a run folder, by default `<experiment>_MorphoBricks_Preprocessing`. CellPatcher reads
   every image and mask through this run; a run without a published description is refused
   (`A_DESCRIPTION_REQUIRED`).
2. **Write the settings file** (every setting with its default and help), then change what you need:

   ```bash
   cellpatcher settings -o cellpatcher.toml          # add --mode grid for another patch mode
   ```

3. **Patch the run folder:**

   ```bash
   cellpatcher run ./experiment_MorphoBricks_Preprocessing --settings cellpatcher.toml
   ```

   `--set KEY=VALUE` changes one setting for this run (`--set 'common.mode="grid"' --set grid.tile_size=64`),
   and `cellpatcher check` runs every check without writing anything. The notebook
   (`notebooks/CellPatcher/CellPatcher.ipynb`) and `cellpatcher.run_folder(run_folder, settings=...)`
   in Python are the same call: the same settings give the same files.

## Common user-facing APIs vs advanced helpers

**Common user-facing APIs**
- `load_settings`, `update_settings`, `save_settings`, `default_settings`
- `run_folder` (a preprocessing run) and `run_patching` (arrays in memory)
- `CellPatcherConfig` and config dataclasses (what the settings make, for advanced use)
- `read_array` and `validate_image_and_mask_folders`
- `scan_cell_patch_size`
- `prepare_image_for_patching` and `iter_image_planes_for_patching`

**Advanced helpers**
- low-level strategy classes
- axis utilities
- extract/resize/export helper functions
- other lower-level utility APIs

## Quick start: Python API

- Start here: [Quick start](quick_start.md)
- More usage patterns: [API examples](api_examples.md)
- Full options and fields: [Configuration reference](configuration_reference.md)

## Settings: load, change, run

One settings file (TOML) drives every route. `cellpatcher settings -o FILE` writes every setting
with its default and help (the defaults are in `src/cellpatcher/defaults.toml`). The file holds:

| Section | What it holds |
|---|---|
| `[common]` | What every mode uses: `mode` (`cell`, `grid`, `random` or `whole_fov`; default `cell`), `z_policy`, `z_index`, `t_policy`, `t_index`, `keep_border_objects` (used in cell mode) |
| `[common.filters]`, `[common.export]`, `[common.extraction]`, `[common.matching]`, `[common.normalization]` | The sub-tables every mode uses |
| `[entry]` | How a run picks the cell mode's objects: `mask_id`, `object_set`, `binary_mask_policy` (cell mode only) |
| `[cell]`, `[grid]`, `[random]`, `[whole_fov]` | What only that mode uses |

`[common]` plus the mode's section is one run's settings; the other sections are kept but not used.
The cell-only settings are in `[cell]` (`apply_mask`, `mask_fill_value`, ...), the choice of objects
in `[entry]`, and the border choice is `common.keep_border_objects` (Spec ADR 0013). A file of
v0.11.0 or earlier that still has these keys in `[cell]` is refused, one line per key naming where
to move it; `cellpatcher settings -o FILE` writes a new file.

```python
from cellpatcher import load_settings, run_folder, save_settings, update_settings

settings = load_settings("cellpatcher.toml")  # or load_settings(): every default
settings = update_settings(settings, {
    "common": {"mode": "grid", "normalization": {"enabled": True, "scope": "fov"}},
    "grid": {"tile_size": 64},
})
result = run_folder("./experiment_MorphoBricks_Preprocessing", settings=settings)
save_settings(settings, "cellpatcher.toml")  # the output also holds settings_used.toml
```

In memory, the same settings: `run_patching(images, masks, settings=settings, image_metadata=[...])`
gives the patch arrays (each image's `position_id` and labels in `image_metadata`).

A settings file may keep only what it changes (the rest is the default):

```toml
settings_version = 1

[common]
mode = "grid"

[common.normalization]
enabled = true
scope = "fov"

[grid]
tile_size = 64
```

Only choices are settings. Run facts (axes, labels, paths, `extract_arrays`, `export.enabled`, the
normalization file paths) are refused in a settings file, naming why; the run folder records them,
and `run_folder`'s `output` says where the output goes. The normalization scope words are
`biological_repeat` (default), `fov`, `plane` and `patch`.

`load_settings` also reads old config JSON files and every `run_config.json`. A settings file holding
a run fact, such as a v0.10.0 settings file, is refused: write a new one with `cellpatcher settings -o`.
See [Configuration reference](configuration_reference.md#settings-files).

## Installation / local development

**Local / JupyterLab:**

- From the repository root, install the package: `python -m pip install -e .`
- Add extras as needed:
  - tests: `python -m pip install -e .[test]` (with Ruff and the notebook-runner packages; add `notebook` for the notebook's tests)
  - notebooks: `python -m pip install -e .[notebook]`
  - optional Torch adapter: `python -m pip install -e .[torch]`
  - OME-Zarr images: `python -m pip install -e .[zarr]` (the MorphoBricks preprocessing and
    normalization bricks, used for discovery, pairing and normalization, are core dependencies)
- `requirements.txt` is a pinned notebook/tooling environment snapshot.
- Before a pull request: `python tools/check.py` (pytest, Ruff, the MorphoBricks code rules and the ADR 0014
  gates, against their shrink-only baselines `tools/code_rules_baseline.json` and
  `tools/gates_baseline.json`); `--rules` runs all but pytest.

**The development version, until the next release:** the [first analysis](../usage.md) needs it, because
v0.10.0 has no top-level `cellpatcher.load_settings`. Install it, not editable, into a new virtual environment:

```bash
python -m pip install "cellpatcher @ git+https://github.com/CellMigrationLab/CellPatcher.git@main"
```

An editable install (`pip install -e .` from a clone) also works, but the entry then cannot prove which code
ran, and a rerun is refused with `ENTRY_IDENTITY_UNCERTAIN`.

**A release, anywhere (Google Colab included):**

```bash
pip install "cellpatcher[notebook,zarr] @ git+https://github.com/CellMigrationLab/CellPatcher.git@v0.10.0"
```

The notebook's first cell does this on Colab (pinned to its `RELEASE_TAG`), mounts Google Drive and
enables the widgets; keep the preprocessing run, the experiment and the output folder on Drive.
