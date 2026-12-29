# Command line and settings file

> See also: [Docs map](README.md) · [Entry guide](../usage.md) · [Python examples](api_examples.md) · [Configuration reference](configuration_reference.md)

Load the settings, change what you need, patch a preprocessing run folder. The [entry guide](../usage.md) does
it in Python and says how to get a run folder; this page does it with the command line and a settings file.
The same settings give the same files on every route.

## Patch a run folder

```bash
cellpatcher settings -o cellpatcher.toml
cellpatcher check experiment_MorphoBricks_Preprocessing --settings cellpatcher.toml
cellpatcher run experiment_MorphoBricks_Preprocessing --settings cellpatcher.toml
```

`settings` writes every setting with its default and help (`--mode grid` for another patch mode), `check` runs
every check and writes nothing, and `run` writes the
[output folder](configuration_reference.md#output-folder), by default `<run folder>__cellpatcher`.
`--set KEY=VALUE` changes one setting for this run; text needs its quotes:

```bash
cellpatcher run experiment_MorphoBricks_Preprocessing --settings cellpatcher.toml --output grid_patches \
    --set 'common.mode="grid"' --set grid.tile_size=64
```

When the run recorded several mask types, cell mode needs `--set 'common.matching.mask_type="cells"'` (your type).
If the experiment was moved since the run, say where it is with `--experiment-root` and `--masks-root`.

## The settings file

A file may hold only what it changes; the rest is the default:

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

The same in Python:

```python
from cellpatcher import load_settings, run_folder, save_settings, update_settings

settings = load_settings("cellpatcher.toml")  # or load_settings(): every default
settings = update_settings(settings, {"common": {"mode": "grid"}, "grid": {"tile_size": 64}})
save_settings(settings, "grid.toml")
result = run_folder("experiment_MorphoBricks_Preprocessing", "grid_patches_python", settings=settings)
print(result.output)
```

The sections, what may not be in a settings file, and every setting are in the
[configuration reference](configuration_reference.md#settings-files).

## Arrays in memory

`run_patching` takes the same settings for YX arrays, and writes nothing. Each image needs a `position_id` (or
an `image_file`):

```python
import numpy as np
from cellpatcher import load_settings, run_patching, update_settings

image = np.random.default_rng(0).integers(0, 4096, (512, 512), dtype=np.uint16)
settings = update_settings(load_settings(), {"common": {"mode": "grid"}, "grid": {"tile_size": 128}})
result = run_patching(image, settings=settings, image_metadata=[{"position_id": "fov1"}])
print(len(result.patches), result.patch_arrays[0].shape)  # 16 (128, 128)
```

More in the [Python examples](api_examples.md).

## Installation from a clone

```bash
python -m pip install -e ".[test,zarr,notebook]"
```

| Extra | For |
|---|---|
| `test` | The tests, Ruff and the notebook runner |
| `notebook` | The notebooks |
| `zarr` | OME-Zarr images |
| `torch` | The PyTorch adapter, `cellpatcher.torch_dataset` |

With a release, name the extras too (CellPatcher is not on PyPI):

```bash
python -m pip install "cellpatcher[notebook,zarr] @ git+https://github.com/CellMigrationLab/CellPatcher.git@v0.13.0"
```

An editable install cannot prove which code ran, so it refuses to reuse an output folder
(`ENTRY_IDENTITY_UNCERTAIN`): give a new `--output`. To use the development version for real runs, install
`main` in a new environment instead:

```bash
python -m pip install "cellpatcher @ git+https://github.com/CellMigrationLab/CellPatcher.git@main"
```

`requirements*.txt` and `environment.yaml` are generated for the installers. Before a pull request, see the
[developer notes](../developer/developer_notes.md#checks-before-a-pull-request).
