# CellPatcher

CellPatcher helps you turn microscopy images into reproducible patch datasets without wrestling with custom one-off scripts. It generates patch coordinates (and, if you want, extracted arrays) using segmentation-based cell patches, random patches, grid tiles, and whole-field patches. You can drive everything from interactive notebooks or the Python API.

## What it does

CellPatcher patches an experiment in three steps: the MorphoBricks preprocessing brick describes and checks
the experiment, you write the settings, and CellPatcher cuts the patches of every image of the run.

```text
load the settings → change what you need → run_folder(preprocessing run)  → patches/ (files + tables)
                                          → run_patching(arrays in memory) → PatchRegion metadata + patch arrays
```

Every route takes the same steps with the same settings: Python (`run_folder`, `run_patching`),
the command line (`cellpatcher settings`, `cellpatcher run`) and the notebook (its widgets change the
settings). The command line and the notebook are thin wrappers around the Python.

## What can you use it for?

![CellPatcher patching modes](docs/assets/patching_modes_overview.png)

| Mode | Use it when... | Needs masks? | Typical output |
|---|---|---|---|
| `cell` | You have segmentation labels and want one patch per object/cell. | Yes | One patch per labeled object/cell |
| `random` | You want random fixed-size sampling for controls or coverage checks. | Optional | Random fixed-size patches |
| `grid` | You want deterministic tiling over the image. | No | Regular tiles (with optional overlap/partials) |
| `whole_fov` | You want one patch representing the entire field of view. | No | One patch covering the full image |

In `cell` mode, `cell.patch_size = "auto"` (the default) on a run folder is one side for every
object, fitted to the largest object the run keeps; or give a side in pixels. Objects touching the
image border get no patch unless `common.keep_border_objects = true`. CellPatcher does not label
masks: a mask the run describes as `binary` needs `entry.binary_mask_policy = "connected_components"`.
Every mode's settings, and the columns each patch records, are in the
[Configuration reference](docs/advanced/configuration_reference.md).

## Supported inputs

- **A preprocessing run folder.** Preprocess the experiment with the
  [MorphoBricks preprocessing brick](https://github.com/CellMigrationLab/morphobricks-preprocessing):
  describe the experiment and publish its description in the preprocessing notebook, then run it.
  This gives a run folder, by default `<experiment>_MorphoBricks_Preprocessing`. CellPatcher reads
  every image and mask through this run; a run without a published description is refused
  (`A_DESCRIPTION_REQUIRED`).
- **Arrays in memory**, patched with `run_patching` and the same settings.

Patching modes are 2D Y/X; for C/Z/T data, see `docs/advanced/preprocessing.md`. A run folder's time series
are split with the setting `common.t_policy` (`keep`, `all`, `first` or `select`). Z=1 passes; Z>1 is
refused under every `z_policy` (project or select first with `morphobricks-preprocessing convert --project`).

Note: plane iterator `metadata` (the `t`/`z` indices) reaches `PatchRegion` rows and the export CSV when passed through as `run_patching(..., image_metadata=...)`; the `plane_id` string itself is not mirrored onto `PatchRegion` and still needs an explicit join if you need it. See `docs/advanced/preprocessing.md`.

## What you get

The output folder, by default `<run folder>__cellpatcher` next to the run folder, holds:

| File | What it holds |
|---|---|
| `patches.csv` | One row per patch: its identity, labels, coordinates and file |
| `images.csv` | One row per input image, also those that gave no patch |
| `positions.csv` | One row per position (field of view) |
| `run_config.json` | The full configuration of the run |
| `settings_used.toml` | The settings the run used; `# default` marks each one you left out |
| `morphobricks_entry.json` | The run's record for the other MorphoBricks bricks |
| `<condition>/<biological_repeat>[/<technical_repeat>]/` | The patch files |

Running again with the same settings reuses the output on a released install. An editable install
(`pip install -e .`) cannot prove its code identity, so it refuses to reuse or overwrite the output
(`ENTRY_IDENTITY_UNCERTAIN`): give a new `--output`.

## Get started

[Read the entry guide, How to use CellPatcher](docs/usage.md): install CellPatcher, patch a preprocessing run
folder in Python and check the result. The command line, the settings file and a local installation are in
[Workflow, settings and installation](docs/advanced/workflow.md).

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

### Notebooks

- **Recommended:** `notebooks/CellPatcher/CellPatcher.ipynb`. Its four steps: the preprocessing run (and, only if the experiment was moved, where it is now), the settings, a preview of one image, and the export. The export is `cellpatcher.run_folder`, as `cellpatcher run`: the output goes to `<run folder>__cellpatcher` by default, with the same files. It runs in JupyterLab and in Google Colab, where its first cell mounts Google Drive and installs CellPatcher's release tag.
- **Strategy examples:** `notebooks/CellPatcher_Strategy_Examples/CellPatcher_Strategy_Examples.ipynb` previews the cell, grid, random and whole-FOV strategies on one image of the same preprocessing run (the main notebook's preview, nothing written).
- **PyTorch:** `notebooks/CellPatcher_Pytorch/CellPatcher_Pytorch.ipynb` loads an export of the main notebook with `ExportedPatchTorchDataset` and shows the first batch (needs the `torch` extra; Colab has PyTorch).

All three notebooks share the same first cell: it runs in JupyterLab and Colab, mounts Google Drive on Colab, and installs the release tag.

Open the notebook in Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CellMigrationLab/CellPatcher/blob/main/notebooks/CellPatcher/CellPatcher.ipynb)

## Limitations

- CellPatcher does **not** segment cells; you must provide masks/labels for cell mode.
- CellPatcher does **not** run DINO/Torch inference in the core package.
- Users must provide valid images and, for cell mode, masks/labels.
- A patch is one cell or one region of one field of view. Each cell is a unique individual, not a
  replicate of the others: reproducibility comes from the biological repeats the run records, not from
  the number of patches.

## Documentation

The [advanced documentation index](docs/advanced/README.md) lists every detailed page: the patching modes, the
settings and output reference, the Python examples, preprocessing and normalization, and the developer pages.

- [Documentation map](docs/advanced/README.md)
- [Workflow, settings and installation](docs/advanced/workflow.md)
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
