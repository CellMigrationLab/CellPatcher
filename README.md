# CellPatcher

CellPatcher cuts microscopy images into patches and records where each patch comes from, so that a patch
dataset can be made again exactly. It is a Python package with a command line and notebooks.

## What it does

It reads an experiment through the run folder of
[morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing) and writes patch files with
their tables. Python (`run_folder`), the command line (`cellpatcher run`) and the notebook give the same files.
Use it to make single-cell or tile images for an image model or to look at by eye; it measures nothing.

## What can you use it for?

![CellPatcher patching modes](docs/assets/patching_modes_overview.png)

One patch per cell (`cell`), random patches (`random`), tiles (`grid`) or whole fields of view (`whole_fov`):
[Patching modes](docs/advanced/patching_modes.md).

## Supported inputs

A preprocessing run folder whose experiment description is published, or arrays in memory (`run_patching`).
Patches are 2D; an image with more than one Z plane is refused.

## What you get

Patch files, `patches.csv` (one row per patch), `images.csv`, `positions.csv`, and the settings and record of
the run: [Output folder](docs/advanced/configuration_reference.md#output-folder).

## Get started

```bash
python -m pip install "cellpatcher @ git+https://github.com/CellMigrationLab/CellPatcher.git@v0.13.0"
```

```python
from cellpatcher import load_settings, run_folder, update_settings

# "Cells" is the mask type of your cells; needed when the run has several, as the example data do.
settings = update_settings(load_settings(), {"common": {"matching": {"mask_type": "Cells"}}})
result = run_folder("my_experiment_MorphoBricks_Preprocessing", settings=settings)  # one patch per cell
print(result.output)
```

Next, read the [entry guide](docs/usage.md): it has example data, checks and what to do when a run is refused.

## Limitations

- CellPatcher does not segment cells and runs no deep-learning model: `cell` mode needs your masks.
- Patches of one image are not replicates: replication comes from the biological repeats.

## Documentation

- [Documentation map](docs/advanced/README.md): every page, by task. [Notebooks](notebooks/README.md);
  [CellPatcher.ipynb in Colab](https://colab.research.google.com/github/CellMigrationLab/CellPatcher/blob/main/notebooks/CellPatcher/CellPatcher.ipynb).
- To change the code: [AGENTS.md](AGENTS.md) (the rules) and the [developer notes](docs/developer/developer_notes.md).
- [Changelog](notebooks/CellPatcher/CHANGELOG.md) and [licence](LICENSE) (MIT).
