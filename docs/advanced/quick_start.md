# Quick start

> See also: [Docs map](README.md) · [Quick start](quick_start.md) · [Patching modes](patching_modes.md) · [API examples](api_examples.md) · [Preprocessing](preprocessing.md) · [Config reference](configuration_reference.md)

This page is the shortest path to running CellPatcher, with examples you can copy and paste.

## Install

Install the release as the [entry guide](../usage.md#installation) says. The installation from a clone, for
development, is on [Workflow, settings and installation](workflow.md#installation--local-development).

## Files: patch an experiment through its preprocessing run

1. **Preprocess the experiment** with the MorphoBricks preprocessing brick: describe the experiment
   and publish its description in the preprocessing notebook, then run it. This gives a run folder,
   by default `<experiment>_MorphoBricks_Preprocessing`. CellPatcher takes the run's images, labels,
   IDs, axis roles and mask pairing from it; you give no axes. A run without a published description
   is refused (`A_DESCRIPTION_REQUIRED`).
2. **Write the settings file and change what you need:**

   ```bash
   cellpatcher settings -o cellpatcher.toml          # every setting, its default and help
   ```

3. **Patch the run folder:**

   ```bash
   cellpatcher run ./experiment_MorphoBricks_Preprocessing --settings cellpatcher.toml --set 'common.mode="grid"'
   ```

The same in Python (the notebook `notebooks/CellPatcher/CellPatcher.ipynb` makes the same call):

```python
from cellpatcher import load_settings, run_folder, update_settings

settings = load_settings()  # every default (cell mode), or load_settings("cellpatcher.toml")
settings = update_settings(settings, {"common": {"matching": {"mask_type": "cells"}}})  # None: cell mode takes the only type; random mode uses no mask
result = run_folder("./experiment_MorphoBricks_Preprocessing", settings=settings)
print(result.output)  # ./experiment_MorphoBricks_Preprocessing__cellpatcher
```

The output folder holds the patch files (under `<condition>/<biological_repeat>[/<technical_repeat>]/`),
`patches.csv`, `images.csv`, `positions.csv`, `run_config.json`, the settings used
(`settings_used.toml`) and the run's record (`morphobricks_entry.json`). `cell.patch_size = "auto"`
is fitted to the run (see below).

Running again with the same settings reuses the output on a released install. An editable install
(`pip install -e .`) cannot prove its code identity, so it refuses (`ENTRY_IDENTITY_UNCERTAIN`):
give a new output folder (`run_folder(run, output)`, `--output`).

The experiment is read where the run recorded it. If it moved, give `experiment_root=`
(`--experiment-root`); a moved or copied experiment is checked there, so copy it with its file
times. Images or masks the run did not record (added after it) are refused
(`RUN_FOLDER_UNRECORDED`): run preprocessing again.

The examples below patch arrays in memory with `run_patching` and the same settings. Settings
take YX arrays and keep the patch arrays in memory (`result.patch_arrays`); nothing is exported.
For other arrays, or to export from memory, give `config=CellPatcherConfig(...)` instead (Example C).
Giving both settings and a config is a `TypeError`.

## Data-shape guide (what happens to my data?)

CellPatcher processes data in four stages. Use the tables below as a quick decision matrix.

---

### Stage 1: Preprocessing — getting to 2D

Patching modes work on 2D Y/X arrays. A run folder's images are split into planes by the settings
`common.t_policy` and `common.z_policy`. For arrays in memory, resolve Z, T and C first with these
helpers:

| Your input | Goal | Helper to use | Result |
|---|---|---|---|
| `YX` image (grayscale / single-channel) | Already 2D | Use directly — no helper needed | `YX` array |
| `CYX` or `YXC` image (multichannel, including RGB) | Keep all channels | A config with `image_axes="CYX"` or `"YXC"` | Channels kept through extraction, masking and resize |
| `ZYX` stack (more than one Z plane) | Single projected plane | A recorded projection in morphobricks-preprocessing | `YX` image to patch |
| `TYX` time series | One run per frame | `iter_image_planes_for_patching(image, "TYX", t_policy="all")` | Sequence of `YX` arrays |
| `TYX` image + `TYX` labels (cell mode) | Patch every frame with matched labels | `iter_cell_planes_for_patching(image, "TYX", labels, "TYX", t_policy="all")` | Sequence of matched 2D pairs |
| `TYX` image + `YX` labels (cell mode) | Select one image frame, keep 2D labels | `iter_cell_planes_for_patching(image, "TYX", labels, "YX", t_policy="select"/"first")` | Single 2D pair |
| `TCYX` image + `TYX` labels (cell mode) | Expand T, keep channels | `iter_cell_planes_for_patching(image, "TCYX", labels, "TYX", t_policy="all")` | Sequence of `CYX` images with `YX` labels |
| Any layout without labels (`random`, `grid`, `whole_fov`) | Select one plane, or one run per plane | `prepare_image_for_patching(...)` to select; `iter_image_planes_for_patching(...)` per plane | `YX` array or sequence of `YX` arrays |

> **Z projection:** CellPatcher projects no Z axis: `z_policy="max"`, `"mean"` and `"sum"` are refused (`project_axis` refuses them over Z too). The valid values are `keep`, `all`, `first` and `select`, and Z>1 is refused under each: a real Z stack raises `ZStackNotSupportedError` under every `z_policy`, as do the public helpers `select_axis_index` and `project_axis`. To reduce a stack to one plane, use a recorded projection step in [morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing) (`morphobricks-preprocessing convert --project`).

> **Principle:** CellPatcher never silently projects Z/T axes, merges channels, or normalizes intensities. All preprocessing is explicit.

See [Preprocessing](preprocessing.md) for full details, policy options, and examples.

---

### Stage 2: Patching — how regions are generated

Once you have a 2D image (and labels for cell mode), choose a patching mode with `common.mode`.

| You want | Mode | Key settings |
|---|---|---|
| One patch per segmented cell/object | `cell` | `cell.patch_size`, optionally `cell.apply_mask` |
| Fixed-size random patches (controls, random coverage) | `random` | `random.patch_size`, `random.n_patches` |
| Deterministic full-image tiling | `grid` | `grid.tile_size`, `grid.overlap` |
| One patch per full field of view | `whole_fov` | `common.extraction.output_size` for a fixed resize |

**Cell mode sizing tip:** use `scan_cell_patch_size(...)` to get a dataset-wide recommended fixed
patch size. `cell.patch_size = "auto"` differs by route:

- in memory (`run_patching`), each cell gets its own size from its bounding box;
- on a run folder (`run_folder`, `cellpatcher run`, the notebook), it is one size for every object,
  fitted to the run's largest kept object.

See [Patching modes](patching_modes.md) for mode details, figures, and common pitfalls.

---

### Stage 3: Patch processing and filtering

After regions are generated, extraction can clear pixels outside the cell and resize, and filters
can drop low-information patches.

| You want | Setting | Behavior |
|---|---|---|
| Keep native extracted patch size | `common.extraction.output_size` unset (default) | Patches keep their cropped size |
| Resize patches to a fixed model-ready size | `common.extraction.output_size = 224` | Each patch is resized to that square size |
| Clear pixels outside each selected cell (cell mode) | `cell.apply_mask = true` | Non-cell pixels are set to `cell.mask_fill_value` before resize/export |
| Keep only cells in an area range (cell mode) | `cell.min_area`, `cell.max_area` | Objects outside the range get no patch |
| Keep only patches with enough intensity/content | `common.filters.min_mean_intensity`, `common.filters.min_foreground_fraction` | Low-information patches are dropped |

Area limits and filters can be combined: area limits act on objects, filters on patches.

> **Tip:** apply filtering before export/training to reduce storage and avoid downstream sampling from low-quality patches.

See [Config reference](configuration_reference.md) for full filtering options and thresholds.

---

### Stage 4: Export and consumption

After patching, choose how to use the results.

| Goal | How | Output / API |
|---|---|---|
| Patch files + tables on disk | `run_folder` / `cellpatcher run` (always exported) | `common.export.image_format`: `tif` (default), `tiff` or `npy` (recommended for Torch) |
| In-memory arrays only | `run_patching(..., settings=...)` | `result.patch_arrays` |
| Export from memory | `run_patching(..., config=...)` with `ExportConfig(enabled=True)` and `common.output_dir` | Patch files, `patches.csv`, `images.csv`, `positions.csv` and `run_config.json` in `output_dir` (Example C) |
| Live Torch dataset (no disk round-trip) | `run_patching` | `PatchTorchDataset(images, result.patches, tensor_config=PatchTensorConfig(scale_policy="none"))` |
| Torch dataset from exported files | Export to disk first, then load | `ExportedPatchTorchDataset("<output>/patches.csv", axes=..., tensor_config=PatchTensorConfig(scale_policy="none"))` |

> **DINO/model recommendation:** keep CellPatcher responsible for coordinates, masking, resize, and export; apply channel merge and model normalization in your Torch transform. This decouples patch generation from model experiments so you can iterate channel and normalization strategies without regenerating patches.

See [API examples](api_examples.md) for end-to-end patterns and Torch dataset usage.

## Quick start examples

In memory, each image needs a `position_id` (or an `image_file`) in `image_metadata`: an unnamed
image is refused.

### Example A — cell mode with scan + `apply_mask`

```python
import numpy as np
from cellpatcher import load_settings, run_patching, scan_cell_patch_size, update_settings

# An image and its instance labels (0 is background, each other integer one object)
image = np.random.randint(0, 4096, (256, 256), dtype=np.uint16)
labels = np.zeros((256, 256), dtype=np.uint8)
labels[60:140, 80:170] = 1
labels[150:220, 30:110] = 2

summary = scan_cell_patch_size(image_shapes=image.shape, labels_list=labels)
patch_size = summary.recommended_size("p95") or summary.recommended_size("max")

settings = update_settings(load_settings(), {
    "common": {"mode": "cell", "extraction": {"output_size": 128}},
    "cell": {"patch_size": patch_size, "apply_mask": True},
})
result = run_patching(image, labels, settings=settings, image_metadata=[{"position_id": "fov1"}])
print(len(result.patches), result.patch_arrays[0].shape)
```

### Example B — grid mode

```python
import numpy as np
from cellpatcher import load_settings, run_patching, update_settings

image = np.random.randint(0, 4096, (512, 512), dtype=np.uint16)

settings = update_settings(load_settings(), {
    "common": {"mode": "grid", "extraction": {"output_size": 64}},
    "grid": {"tile_size": 128, "overlap": 0.0, "include_partial": False},
})
result = run_patching(image, settings=settings, image_metadata=[{"position_id": "fov1"}])
print(len(result.patches), result.patch_arrays[0].shape)
```

### Example C — dataset-wide max cell box -> masked patches -> DINO size (with preprocessing + Torch-compatible export)

One patch per segmented cell, sized from the largest cell in the dataset, resized for DINO-style
inputs and exported so Torch can load it. The planes keep their channels (CYX) and are exported
from memory, which settings cannot express, so this example builds a config:

```python
import numpy as np
from cellpatcher import (
    CellConfig,
    CellPatcherConfig,
    CommonConfig,
    ExportConfig,
    ExtractionConfig,
    iter_cell_planes_for_patching,
    run_patching,
    scan_cell_patch_size,
)
from cellpatcher.torch_dataset import ExportedPatchTorchDataset, PatchTensorConfig

# Two time-lapse images (T=3, C=2) with their instance labels per time point (TYX).
rng = np.random.default_rng(0)
raw_images = [rng.integers(0, 4096, (3, 2, 256, 256), dtype=np.uint16) for _ in range(2)]
raw_labels = []
for _ in raw_images:
    labels = np.zeros((3, 256, 256), dtype=np.uint16)
    labels[:, 60:140, 80:170] = 1
    labels[:, 150:220, 30:110] = 2
    raw_labels.append(labels)

# Split T into 2D planes; each image plane keeps its channels (CYX), each label plane is YX.
prepared_images, prepared_labels, prepared_metadata = [], [], []
for index, (raw_image, raw_label) in enumerate(zip(raw_images, raw_labels)):
    for item in iter_cell_planes_for_patching(raw_image, "TCYX", raw_label, "TYX", t_policy="all"):
        prepared_images.append(item.image)  # CYX
        prepared_labels.append(item.labels)  # YX
        prepared_metadata.append({**item.metadata, "position_id": f"fov{index}"})  # its t and position

summary = scan_cell_patch_size(
    image_shapes=[image.shape for image in prepared_images],
    labels_list=prepared_labels,
    image_axes="CYX",
    mask_axes="YX",
)
patch_size = summary.recommended_size("max")  # one side for every cell: the largest box

# A config, not settings: settings take YX arrays and keep the result in memory, and these
# planes are CYX and are exported to output_dir.
config = CellPatcherConfig(
    mode="cell",
    common=CommonConfig(
        image_axes="CYX",
        mask_axes="YX",
        extract_arrays=True,
        output_dir="outputs/cell_dino_patches",
    ),
    cell=CellConfig(patch_size=patch_size, center_on="centroid"),
    extraction=ExtractionConfig(apply_mask=True, output_size=224),
    export=ExportConfig(enabled=True, image_format="npy", save_metadata_csv=True),
)
result = run_patching(prepared_images, prepared_labels, config=config, image_metadata=prepared_metadata)
# result.patch_arrays: masked, resized CYX arrays; result.metadata_file: outputs/cell_dino_patches/patches.csv

torch_ds = ExportedPatchTorchDataset(
    result.metadata_file,  # patches.csv; the patch files are found beside it
    axes="CYX",
    # Both named: the channels as exported, the values as exported (nothing rescaled).
    tensor_config=PatchTensorConfig(channel_policy="keep", scale_policy="none"),
)
sample = torch_ds[0]  # sample["image"]: a CHW tensor of 2 channels; map them to 3 in your transform
```

Notes:

- `scan_cell_patch_size` reports dataset-wide `max_bbox_height` and `max_bbox_width`.
- In memory, `cell.patch_size = "auto"` gives each cell its own square size; through `run_folder`, the command line and the notebook it is one size fitted to the run.
- For one fixed size across the whole dataset, use `summary.recommended_size("max")`.
- Cell mode uses square patches, so dataset-wide fixed sizing should be a single int.
- `apply_mask` clears pixels outside each selected label before resize/export.
- Patching remains 2D `Y/X`; for C/Z/T data, use explicit preprocessing helpers first.
- `.npy` export works well with `ExportedPatchTorchDataset` for Torch ingestion; give it the axes the patches were exported with (`CYX` here).

#### DINO preprocessing policy (explicit recommendation)

For model-facing pipelines (for example DINO/DINOv2), we recommend splitting responsibilities:

- **CellPatcher stage (patch generation):** coordinate generation, optional cell masking, resize, and optional `.npy` export.
- **Torch stage (model input):** channel merge strategy (for example 6-channel Cell Painting -> 3-channel RGB) and model normalization.

This keeps core patch generation model-agnostic and lets you iterate on channel/normalization strategy without regenerating patches.

Practical guidance:

- `PatchTensorConfig` needs an explicit `scale_policy` (an omitted one is a `TypeError`), and its `channel_policy` defaults to `"keep"`: nothing is rescaled or repeated unless asked.
- `PatchTensorConfig(channel_policy="repeat_to_rgb", scale_policy=...)` supports only 1- or 3-channel patches; each item records the repetition (`channel_repeat`).
- For other channel counts (for example 2, or 6 for Cell Painting), implement an explicit mapping to 3 channels in your Torch transform.
- Apply DINO/ImageNet-style normalization in that same transform stage.
- `scale_policy="none"` is the only scale policy: normalize with the `common.normalization` settings or in your transform.

Visual QA tip (recommended):

- Keep an intermediate exported/inspectable artifact for validation (for example masked/resized `.npy` patches from CellPatcher).
- Add a small debug utility in your training/inference code that saves a few post-transform RGB tensors to PNG so you can visually verify channel merge + normalization outputs.

## Next steps

- Patching mode guide: [patching_modes.md](patching_modes.md)
- API examples: [api_examples.md](api_examples.md)
- Multidimensional preprocessing: [preprocessing.md](preprocessing.md)
- Every setting and output column: [configuration_reference.md](configuration_reference.md)
