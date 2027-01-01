# How to use CellPatcher

From installation to the patches of a first experiment, in Python. The [documentation map](advanced/README.md)
lists the other pages.

## Before you start

You need Python 3.11 to 3.14 and Git. CellPatcher does not read loose image files: it patches the images of
an experiment that the [MorphoBricks preprocessing brick](https://github.com/CellMigrationLab/morphobricks-preprocessing)
has described and checked, through the run folder that preprocessing wrote. CellPatcher does **not** segment
cells; you must provide masks/labels for cell mode.

Decide two things before the first run, because CellPatcher never guesses them: the patch mode (`cell`,
`grid`, `random` or `whole_fov`; the [patching mode guide](advanced/patching_modes.md) helps you choose),
and, when the run recorded several mask types, which one to use.

## Installation

Install the latest release, v0.13.0, into a new virtual environment:

```bash
python -m pip install "cellpatcher @ git+https://github.com/CellMigrationLab/CellPatcher.git@v0.13.0"
```

This installs CellPatcher with the MorphoBricks preprocessing and normalization bricks, which are core
dependencies. The extras (notebooks, OME-Zarr images, PyTorch, tests) and an
installation from a clone are [here](advanced/quick_start.md#installation-from-a-clone).
If you use several MorphoBricks programs in one environment, upgrade them all at the same time.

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
`common.t_policy` ([time series and other axes](advanced/preprocessing.md)).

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
writes the output folder, by default `<run folder>__cellpatcher` next to the run folder. The
[command line](advanced/quick_start.md) runs the same analysis.

The notebook [CellPatcher.ipynb](../notebooks/CellPatcher/CellPatcher.ipynb) makes the same call from its
widgets, and [CellPatcher_Strategy_Examples.ipynb](../notebooks/CellPatcher_Strategy_Examples/CellPatcher_Strategy_Examples.ipynb)
previews each mode on one image of your run, nothing written. To open them on your own computer, install
`"cellpatcher[notebook]"` ([how](advanced/quick_start.md#installation-from-a-clone)) and JupyterLab, download the
`.ipynb` file and run `jupyter lab`.

## Change the settings

One [settings file](advanced/quick_start.md#the-settings-file) (TOML) drives every route.
`load_settings("cellpatcher.toml")` reads one (or `load_settings()`: every default), `update_settings` changes
what you need, and `save_settings` writes it.
For example, `update_settings(settings, {"common": {"mode": "grid"}, "grid": {"tile_size": 64}})` cuts
64-pixel grid tiles instead of cell patches.

In `cell` mode, `cell.patch_size = "auto"` (the default) on a run folder is one side for every object, fitted
to the largest object the run keeps; or give a side in pixels. Objects touching the image border get no patch
unless `common.keep_border_objects = true`. A patch that reaches over the edge of its image ends there, so it is
smaller: in the example, 124 of the 298 patches have the full size. If all must have one size, for example to
batch them for a model, [choose how](advanced/patching_modes.md#one-size-for-every-patch). When the run recorded
several mask types, choose one with `common.matching.mask_type`.

The [configuration reference](advanced/configuration_reference.md) lists every setting with its default.
Compare only patches made with identical settings. Sizes are in pixels, not micrometres: do not mix images of
different pixel sizes in one patch set. With the default `cell.apply_mask = false`, a cell patch also shows the
neighbouring cells.

## Check that it worked

The example prints the output folder and the number of patches. The
[output folder](advanced/configuration_reference.md#output-folder) holds the patch files, three tables
(`patches.csv`, `images.csv`, `positions.csv`), the settings used and the run's record.

Fewer patches than objects is expected with the defaults: objects touching the image border get no patch.
Open `images.csv` to see which images gave no patch, and look at a few patch files before using them. Each
patch is one cell or one region of one field of view; reproducibility comes from the biological repeats the
run records, not from the number of patches.

### Join the tables

`image_id` is not unique: every folder of patch files starts at `image_0000` again. Join on the four columns below
([every column](output-tables.md)). This needs pandas (`python -m pip install pandas`); replace `my_output_folder`.

<!-- usage: join-tables -->
```python
from pathlib import Path

import pandas as pd
import tifffile

out = Path("my_output_folder")  # the folder the first analysis printed
patches = pd.read_csv(out / "patches.csv", dtype=str)  # text: a repeat named 01 stays 01
images = pd.read_csv(out / "images.csv", dtype=str)
positions = pd.read_csv(out / "positions.csv", dtype=str)
image = ["condition", "biological_repeat", "technical_repeat", "image_id"]
position = ["condition", "biological_repeat", "technical_repeat", "position_id"]
joined = patches.merge(images[[*image, "n_patches"]], on=image, validate="many_to_one")
joined = joined.merge(positions[[*position, "repeat_group"]], on=position, validate="many_to_one")
array = tifffile.imread(out / patches["patch_file"][0])  # one patch; its axes are in output_axes
print(len(joined), array.shape)
```

To analyse the patches in MorphoCoverage, give `positions.csv` as the FOV table, which carries the run's repeat
groups. MorphoCoverage 0.5.1 refuses its column `image_files`:
[remove it first](advanced/configuration_reference.md#positionscsv).

## If something does not work

- **The analysis is refused.** CellPatcher refuses rather than guesses, and the message says what to change;
  the entry's refusals carry a short code, such as `ENTRY_SETTING_INVALID` (a setting that is unknown, out of
  its choices or a fact the run records).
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

Refusals of a normalization are in the [normalization guide](advanced/normalization.md#checks-and-messages).
