# How to use CellPatcher

This guide takes you from installation to the patches of a first experiment, in Python, and shows how to
check the result. The command line, the settings file, every patch mode and the full references are listed
in the [advanced documentation](advanced/README.md).

## Before you start

You need Python 3.11 to 3.14 and Git. CellPatcher does not read loose image files: it patches the images of
an experiment that the [MorphoBricks preprocessing brick](https://github.com/CellMigrationLab/morphobricks-preprocessing)
has described and checked, through the run folder that preprocessing wrote. CellPatcher does **not** segment
cells; you must provide masks/labels for cell mode.

Decide two things before the first run, because CellPatcher never guesses them: the patch mode (`cell`,
`grid`, `random` or `whole_fov`; the [patching mode guide](advanced/patching_modes.md) helps you choose),
and, when the run recorded several mask types, which one to use.

## Installation

Install the latest release, v0.12.0, into a new virtual environment:

```bash
python -m pip install "cellpatcher @ git+https://github.com/CellMigrationLab/CellPatcher.git@v0.12.0"
```

This installs CellPatcher with the MorphoBricks preprocessing and normalization bricks, which are core
dependencies. The extras (the notebooks, OME-Zarr images, the PyTorch adapter and the tests) and an
installation from a clone are on [Workflow, settings and installation](advanced/workflow.md#installation--local-development).
In one environment, install and update all MorphoBricks programs together.

## Prepare your inputs

CellPatcher takes one input, the preprocessing run folder:

1. **Describe the experiment** and publish its description: its conditions, biological repeats, channels
   and masks.
2. **Run preprocessing.** This gives a run folder, by default `<experiment>_MorphoBricks_Preprocessing`.
   CellPatcher takes the run's images, labels, IDs, axis roles and mask pairing from it; you give no axes.
   A run without a published description is refused (`A_DESCRIPTION_REQUIRED`).

How to do both is on two short pages of preprocessing:
[Organise your data](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/organise-your-data.md)
and [Register your dataset](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/usage.md).

**No images yet?** [Example data](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/advanced/example-data.md)
gives 12 small public images with cell and nucleus masks, and the code that makes the run folder
`example/my_experiment_MorphoBricks_Preprocessing` of them.

For cell mode, each mask is a label image: each object has its own positive integer label and the background
is 0. CellPatcher does not label masks: a mask the run describes as `binary` needs
`entry.binary_mask_policy = "connected_components"`. Patching modes are 2D Y/X; Z>1 is refused under every
`z_policy` (project first with `morphobricks-preprocessing convert --project`), and time series are split with
`common.t_policy` ([preprocessing guide](advanced/preprocessing.md)).

## Your first analysis

This example cuts one patch per object of the run's mask, with every default setting. Replace
`my_experiment_MorphoBricks_Preprocessing` with your run folder.

<!-- usage: first-analysis -->
```python
from pathlib import Path

from cellpatcher import load_settings, read_patch_table, run_folder

run = "my_experiment_MorphoBricks_Preprocessing"  # your preprocessing run folder
settings = load_settings()  # every default: cell mode, one patch per object
run_folder(run, settings=settings, check=True)  # every check and refusal, nothing written
result = run_folder(run, settings=settings)
patches, _ = read_patch_table(Path(result.output) / "patches.csv")
print(result.output, len(patches))
```

If the run recorded several mask types, the example stops and names them. Choose one: the example data have
`Cells` and `Nuclei`, so replace the line `settings = load_settings()` with

```python
from cellpatcher import update_settings

settings = update_settings(load_settings(), {"common": {"matching": {"mask_type": "Cells"}}})
```

This gives 298 patches, one for each cell that does not touch the image border.

The first call runs every check without writing anything. The second patches every image of the run and
writes the output folder, by default `<run folder>__cellpatcher` next to the run folder. The command line runs
the same analysis (`cellpatcher check`, then `cellpatcher run`;
[workflow](advanced/workflow.md#start-here)).

The notebook [CellPatcher.ipynb](../notebooks/CellPatcher/CellPatcher.ipynb) makes the same call from its
widgets, and [CellPatcher_Strategy_Examples.ipynb](../notebooks/CellPatcher_Strategy_Examples/CellPatcher_Strategy_Examples.ipynb)
previews each mode on one image of your run, nothing written.

## Change the settings

One settings file (TOML) drives every route. `load_settings("cellpatcher.toml")` reads one (or
`load_settings()`: every default), `update_settings` changes what you need, and `save_settings` writes it.
For example, `update_settings(settings, {"common": {"mode": "grid"}, "grid": {"tile_size": 64}})` cuts
64-pixel grid tiles instead of cell patches. `[common]` plus the mode's section is one run's settings; the
other sections are kept but not used.

In `cell` mode, `cell.patch_size = "auto"` (the default) on a run folder is one side for every object, fitted
to the largest object the run keeps; or give a side in pixels. Objects touching the image border get no patch
unless `common.keep_border_objects = true`. When the run recorded several mask types, choose one with
`common.matching.mask_type`.

[Workflow, settings and installation](advanced/workflow.md#settings-load-change-run) explains the settings
file, and the [configuration reference](advanced/configuration_reference.md) lists every setting with its
default. Compare only patches made with identical settings.

## Check that it worked

The example prints the output folder and the number of patches. The output folder holds the patch files
(under `<condition>/<biological_repeat>[/<technical_repeat>]/`), `patches.csv` (one row per patch: its
identity, labels, coordinates and file), `images.csv` (one row per input image, also those that gave no
patch), `positions.csv` (one row per position, a field of view), `run_config.json`, the settings used
(`settings_used.toml`) and the run's record (`morphobricks_entry.json`).

Fewer patches than objects is expected with the defaults: objects touching the image border get no patch.
Open `images.csv` to see which images gave no patch, and look at a few patch files before using them. Each
patch is one cell or one region of one field of view; reproducibility comes from the biological repeats the
run records, not from the number of patches. Every column is defined in the
[configuration reference](advanced/configuration_reference.md#output-folder). To analyse the patches in
MorphoCoverage, give `positions.csv` as the FOV table: it carries the run's repeat groups
([`positions.csv`](advanced/configuration_reference.md#positionscsv)).

## If something does not work

- **The analysis is refused.** CellPatcher refuses rather than guesses, and the message says what to change;
  the entry's refusals carry a short code, such as `ENTRY_SETTING_INVALID` (a setting that is unknown, out of
  its choices or a fact the run records).
- **`ImportError: cannot import name 'load_settings'`**: an old release (v0.10.0) is installed; install
  v0.12.0 ([installation](#installation)).
- **`A_DESCRIPTION_REQUIRED`**: publish the experiment's description
  ([Register your dataset](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/usage.md)),
  then run preprocessing again.
- **The run recorded several mask types** (cell mode, or random mode with a mask): set `common.matching.mask_type` to the one to use. Random mode with no mask type samples the whole image.
- **`RUN_FOLDER_UNRECORDED`**: images or masks were added after the run; run preprocessing again.
- **`ENTRY_IDENTITY_UNCERTAIN`**: an editable install (`pip install -e .`) cannot prove its code identity, so
  it refuses to reuse or overwrite the output: give a new output folder (`run_folder(run, output)`).
- **`A_MASK_NOT_INSTANCES`**: the mask is described as `binary`; set
  `entry.binary_mask_policy = "connected_components"`, or write real instance labels.
- **A Z-stack is refused**: Z>1 is refused under every `z_policy`; project it in preprocessing first.

The [quick start](advanced/quick_start.md), the [normalization guide](advanced/normalization.md) (its
messages table) and the [configuration reference](advanced/configuration_reference.md) give more detail.
