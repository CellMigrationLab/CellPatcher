# CellPatcher

CellPatcher helps you turn microscopy images into reproducible patch datasets without wrestling with custom one-off scripts. It generates patch coordinates (and, if you want, extracted arrays) using segmentation-based cell patches, random patches, grid tiles, and whole-field patches. You can drive everything from interactive notebooks or the Python API.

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

   `--set KEY=VALUE` changes one setting for this run (`--set common.mode=grid --set grid.tile_size=64`),
   and `cellpatcher check` runs every check without writing anything. The notebook
   (`notebooks/CellPatcher/CellPatcher.ipynb`) and `cellpatcher.run_folder(run_folder, settings=...)`
   in Python are the same call: the same settings give the same files.

**What you get.** The output folder, by default `<run folder>__cellpatcher` next to the run folder, holds:

| File | What it holds |
|---|---|
| `patches.csv` | One row per patch: its identity, labels, coordinates and file |
| `images.csv` | One row per input image, also those that gave no patch |
| `positions.csv` | One row per position (field of view) |
| `run_config.json` | The full configuration of the run |
| `settings_used.toml` | The settings the run used |
| `morphobricks_entry.json` | The run's record for the other MorphoBricks bricks |
| `<condition>/<biological_repeat>[/<technical_repeat>]/` | The patch files |

Running again with the same settings reuses the output on a released install. An editable install
(`pip install -e .`) cannot prove its code identity, so it refuses to reuse or overwrite the output
(`ENTRY_IDENTITY_UNCERTAIN`): give a new `--output`.

**Where to read next.**

- Choosing a patch mode: [Patching mode guide](docs/advanced/patching_modes.md), or the notebook
  `notebooks/CellPatcher_Strategy_Examples/CellPatcher_Strategy_Examples.ipynb` (each mode on one
  image of your run, nothing written).
- Every setting, output column and refusal: [Configuration reference](docs/advanced/configuration_reference.md).
- Python examples, also for arrays in memory: [Quick start](docs/advanced/quick_start.md) and
  [API examples](docs/advanced/api_examples.md).
- Normalizing intensities with the preprocessing statistics: [Normalization guide](docs/advanced/normalization.md).
- Z/T/C data: [Preprocessing guide](docs/advanced/preprocessing.md).
- Training in PyTorch: `notebooks/CellPatcher_Pytorch/CellPatcher_Pytorch.ipynb` loads an export as tensors.
- What changed between versions: [CHANGELOG](notebooks/CellPatcher/CHANGELOG.md).

## Patching modes at a glance

![CellPatcher patching modes](docs/assets/patching_modes_overview.png)

| Mode | Use it when... | Needs masks? | Typical output |
|---|---|---|---|
| `cell` | You have segmentation labels and want one patch per object/cell. | Yes | One patch per labeled object/cell |
| `random` | You want random fixed-size sampling for controls or coverage checks. | Optional | Random fixed-size patches |
| `grid` | You want deterministic tiling over the image. | No | Regular tiles (with optional overlap/partials) |
| `whole_fov` | You want one patch representing the entire field of view. | No | One patch covering the full image |

In `cell` mode, `cell.patch_size = "auto"` (the default) on a run folder is one side for every
object, fitted to the largest object the run keeps; or give a side in pixels. Objects touching the
image border get no patch unless `cell.keep_border_objects = true`. CellPatcher does not label
masks: a mask the run describes as `binary` needs `cell.binary_mask_policy = "connected_components"`.
Every mode's settings, and the columns each patch records, are in the
[Configuration reference](docs/advanced/configuration_reference.md).

## Workflow at a glance

```text
load the settings → change what you need → run_folder(preprocessing run)  → patches/ (files + tables)
                                          → run_patching(arrays in memory) → PatchRegion metadata + patch arrays
```

Every route takes the same steps with the same settings: Python (`run_folder`, `run_patching`),
the command line (`cellpatcher settings`, `cellpatcher run`) and the notebook (its widgets change the
settings). The command line and the notebook are thin wrappers around the Python.

## Quick start: notebooks

- **Recommended:** `notebooks/CellPatcher/CellPatcher.ipynb`. Its four steps: the preprocessing run (and, only if the experiment was moved, where it is now), the settings, a preview of one image, and the export. The export is `cellpatcher.run_folder`, as `cellpatcher run`: the output goes to `<run folder>__cellpatcher` by default, with the same files. It runs in JupyterLab and in Google Colab, where its first cell mounts Google Drive and installs CellPatcher's release tag.
- **Strategy examples:** `notebooks/CellPatcher_Strategy_Examples/CellPatcher_Strategy_Examples.ipynb` previews the cell, grid, random and whole-FOV strategies on one image of the same preprocessing run (the main notebook's preview, nothing written).
- **PyTorch:** `notebooks/CellPatcher_Pytorch/CellPatcher_Pytorch.ipynb` loads an export of the main notebook with `ExportedPatchTorchDataset` and shows the first batch (needs the `torch` extra; Colab has PyTorch).

All three notebooks share the same first cell: it runs in JupyterLab and Colab, mounts Google Drive on Colab, and installs the release tag.

Open the notebook in Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CellMigrationLab/CellPatcher/blob/main/notebooks/CellPatcher/CellPatcher.ipynb)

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

- Start here: [Quick start](docs/advanced/quick_start.md)
- More usage patterns: [API examples](docs/advanced/api_examples.md)
- Full options and fields: [Configuration reference](docs/advanced/configuration_reference.md)

## Settings: load, change, run

One settings file (TOML) drives every route. `cellpatcher settings -o FILE` writes every setting
with its default and help (the defaults are in `src/cellpatcher/defaults.toml`). The file holds:

| Section | What it holds |
|---|---|
| `[common]` | What every mode uses: `mode` (`cell`, `grid`, `random` or `whole_fov`; default `cell`), `z_policy`, `z_index`, `t_policy`, `t_index` |
| `[common.filters]`, `[common.export]`, `[common.extraction]`, `[common.matching]`, `[common.normalization]` | The sub-tables every mode uses |
| `[cell]`, `[grid]`, `[random]`, `[whole_fov]` | What only that mode uses |

`[common]` plus the mode's section is one run's settings; the other sections are kept but not used.
The cell-only settings are in `[cell]`: `object_set`, `mask_id`, `apply_mask`, `mask_fill_value` and
`keep_border_objects`.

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
See [Configuration reference](docs/advanced/configuration_reference.md#settings-files).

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

**A release, anywhere (Google Colab included):**

```bash
pip install "cellpatcher[notebook,zarr] @ git+https://github.com/CellMigrationLab/CellPatcher.git@v0.10.0"
```

The notebook's first cell does this on Colab (pinned to its `RELEASE_TAG`), mounts Google Drive and
enables the widgets; keep the preprocessing run, the experiment and the output folder on Drive.

## Optional preprocessing for multidimensional data

Patching modes are 2D Y/X; for C/Z/T data, see `docs/advanced/preprocessing.md`. A run folder's time series
are split with the setting `common.t_policy` (`keep`, `all`, `first` or `select`). Z=1 passes; Z>1 is
refused under every `z_policy` (project or select first with `morphobricks-preprocessing convert --project`).

Note: plane iterator `metadata` (the `t`/`z` indices) reaches `PatchRegion` rows and the export CSV when passed through as `run_patching(..., image_metadata=...)`; the `plane_id` string itself is not mirrored onto `PatchRegion` and still needs an explicit join if you need it. See `docs/advanced/preprocessing.md`.

## Limitations / non-goals

- CellPatcher does **not** segment cells; you must provide masks/labels for cell mode.
- CellPatcher does **not** run DINO/Torch inference in the core package.
- Users must provide valid images and, for cell mode, masks/labels.

## More documentation

- [Documentation map](docs/advanced/README.md)
- [Quick start](docs/advanced/quick_start.md)
- [Patching mode guide](docs/advanced/patching_modes.md)
- [API examples](docs/advanced/api_examples.md)
- [Preprocessing guide](docs/advanced/preprocessing.md)
- [Normalization guide](docs/advanced/normalization.md)
- [Configuration reference](docs/advanced/configuration_reference.md)
- [Developer notes](docs/developer/developer_notes.md)
- [Notebook guide](notebooks/README.md)
- [Fixture guide](tests/fixtures/readme.md)

The optional Torch dataset adapter is `cellpatcher.torch_dataset` (the `torch` extra); DINO inference
is not part of the core package (see `docs/advanced/api_examples.md`).

## 🔄 Automatic Template Updates

LabConstrictor can prepare pull requests that keep this repository aligned with improvements in the main template, including updates to GitHub Actions workflows. Complete the one-time [automatic synchronization setup](.tools/docs/template_synchronization.md) to enable these updates.
