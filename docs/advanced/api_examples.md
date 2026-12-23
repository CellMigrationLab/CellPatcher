# API examples

> See also: [Docs map](README.md) · [Quick start](quick_start.md) · [Patching modes](patching_modes.md) · [API examples](api_examples.md) · [Preprocessing](preprocessing.md) · [Config reference](configuration_reference.md)

These examples are for quick copy/paste experimentation. There are two routes, and both take the same settings:

| Route | Call | Input | Output |
| --- | --- | --- | --- |
| Files (main route) | `run_folder(run_folder, settings=...)` | A preprocessing run folder | An output folder of patch files and tables |
| In memory | `run_patching(images, masks, settings=..., image_metadata=...)` | YX NumPy arrays | `result.patches` and `result.patch_arrays`; nothing written |

CellPatcher does not run segmentation or DINO/Torch inference.

## The file route: patch a preprocessing run

Preprocess the experiment with morphobricks-preprocessing first. That gives a run folder, by default
`<experiment>_MorphoBricks_Preprocessing`. Then load the settings, change what you need and patch the run:

```python
from cellpatcher import load_settings, read_patch_table, run_folder, save_settings, update_settings

settings = update_settings(load_settings(), {"common": {"mode": "grid"}, "grid": {"tile_size": 128}})
save_settings(settings, "cellpatcher.toml")  # optional: keep the settings as a file

result = run_folder("experiment_MorphoBricks_Preprocessing", settings="cellpatcher.toml")
print(result.output)  # experiment_MorphoBricks_Preprocessing__cellpatcher

patches, run_config = read_patch_table(result.output / "patches.csv")
```

`settings=` takes a settings file, the settings mapping itself, or an earlier output folder (its settings are reused). The output folder (`output=`, default
`<run folder>__cellpatcher`) holds `patches.csv`, `images.csv`, `positions.csv`, `run_config.json`,
`settings_used.toml` and `morphobricks_entry.json`, with the patch files under
`<condition>/<biological_repeat>[/<technical_repeat>]/`. `check=True` runs every check and writes nothing.

The command line and the notebook make the same call:

```bash
cellpatcher settings -o cellpatcher.toml --mode grid
cellpatcher run experiment_MorphoBricks_Preprocessing --settings cellpatcher.toml --set grid.tile_size=128
```

Running again with the same settings reuses the output on a released install. An editable install
(`pip install -e .`) cannot prove its code identity, so it refuses (`ENTRY_IDENTITY_UNCERTAIN`): give a
new `output=` (`--output`).

## The in-memory route: patch arrays

`run_patching(images, masks, settings=..., image_metadata=...)` patches YX NumPy arrays with the same
settings. The patch arrays are kept in `result.patch_arrays`, and nothing is exported. Use
`read_array(...)` to load a TIFF or NPY file.

Every in-memory image needs an identity: pass `image_metadata=[{"position_id": ...}]`, one entry per
image. An image with neither a `position_id` nor an `image_file` is refused (see "Patch identity" in
[`configuration_reference.md`](configuration_reference.md)).

The examples below assume `image` (a YX array) and `labels` (a YX integer label array) are loaded.

`config=CellPatcherConfig(...)` replaces `settings=` only for what settings cannot express: arrays
other than YX, export to `common.output_dir` from memory, and the table normalization scopes in memory
(`normalization.plane_histograms`). Giving both is a `TypeError`.

## Imports

```python
from cellpatcher import (
    load_settings,
    read_array,
    run_patching,
    scan_cell_patch_size,
    update_settings,
    validate_image_and_mask_folders,
)
```

## Everyday APIs vs advanced helpers

Start with these for almost everything:

- `load_settings` / `update_settings` / `save_settings`
- `run_folder` (a preprocessing run) and `run_patching` (arrays in memory)
- `read_patch_table` / `read_array` / `validate_image_and_mask_folders`
- `scan_cell_patch_size`
- `prepare_image_for_patching` / `iter_image_planes_for_patching`

Reach for these when you want lower-level control:

- `CellPatcherConfig` and the config dataclasses (non-YX arrays, export from memory)
- `strategies`
- low-level `extract` / `resize` / `export` helpers
- axis utilities

## Example 1 — Cell mode with scan + `apply_mask`

A strong default when you want one patch per labeled object, dataset-guided sizing, and masked backgrounds.

```python
summary = scan_cell_patch_size(
    image_shapes=image.shape,
    labels_list=labels,
    image_axes="YX",
    mask_axes="YX",
)
patch_size = summary.recommended_size("p95") or summary.recommended_size("max")
# If the dataset has no included objects, both return 0: check patch_size before using it.

settings = update_settings(load_settings(), {
    "common": {"mode": "cell", "keep_border_objects": False, "extraction": {"output_size": 224}},
    "cell": {"patch_size": patch_size, "min_area": 5, "apply_mask": True},
})

result = run_patching(image, labels, settings=settings, image_metadata=[{"position_id": "fov1"}])
```

## Example 2 — Grid mode export to `.npy`

Use this when you want deterministic tiling plus exported patch files and CSV metadata. On a
preprocessing run, set `common.export.image_format = "npy"` and use `run_folder` (see
[the file route](#the-file-route-patch-a-preprocessing-run)). From memory, export needs a config,
because the output folder and `export.enabled` are not settings:

```python
from cellpatcher import CellPatcherConfig, CommonConfig, ExportConfig, GridConfig

config = CellPatcherConfig(
    mode="grid",
    common=CommonConfig(image_axes="YX", output_dir="./patches_out"),
    grid=GridConfig(tile_size=128, overlap=0.25, include_partial=True),
    export=ExportConfig(enabled=True, image_format="npy", save_metadata_csv=True),
)

result = run_patching(image, config=config, image_metadata=[{"position_id": "fov1"}])
print(result.metadata_file)
```

## Example 3 — Random mode with sampling mask

Use this for random control patches constrained to allowed regions.

```python
sampling_mask = labels > 0

settings = update_settings(load_settings(), {
    "common": {"mode": "random"},
    "random": {"patch_size": 64, "n_patches": 16, "seed": 42},
})

result = run_patching(image, sampling_mask, settings=settings, image_metadata=[{"position_id": "fov1"}])
```

Random sampling is with replacement, so duplicate regions are possible.

## Example 4 — Whole-FOV resize

Use this to produce one resized patch per full field of view.

```python
settings = update_settings(load_settings(), {
    "common": {"mode": "whole_fov", "extraction": {"output_size": 224}},
})

result = run_patching(image, settings=settings, image_metadata=[{"position_id": "fov1"}])
print(len(result.patches))  # 1
```

## Example 5 — List a run's image and mask pairs

Use this to list the image/mask pairs of a preprocessing run. The pairing is the preprocessing run's:
masks are TIFF files named `<image name>_<mask type>.tif` or `<mask type>/<image name>.tif` (see
[`config.matching`](configuration_reference.md)).

```python
# ./masks holds img_01_cells.tif, img_01_nuclei.tif, ...: choose the type.
# pairs is a dict[Path, Path]: {image_path: mask_path} for every image of the run
pairs = validate_image_and_mask_folders(
    image_folder_path="./images",
    mask_folder_path="./masks",
    preprocessing_run="./images_MorphoBricks_Preprocessing",
    mask_type="cells",
)

first_image_path, first_mask_path = next(iter(pairs.items()))
image = read_array(first_image_path)
labels = read_array(first_mask_path)
```

When patching the run with `run_folder`, set `common.matching.mask_type` instead (off: in cell mode the run's only type; in random mode no mask, so patches are drawn from the whole image).

## Example 6 — Filtering background patches

Use filtering to suppress low-signal or background-heavy patches.

```python
settings = update_settings(load_settings(), {
    "common": {
        "mode": "grid",
        "filters": {"min_foreground_fraction": 0.05, "foreground_threshold": "mean"},
    },
    "grid": {"tile_size": 128, "overlap": 0.0, "include_partial": True},
})

result = run_patching(image, settings=settings, image_metadata=[{"position_id": "fov1"}])
```

Here, `foreground_threshold="mean"` sets the threshold to the mean intensity of the whole image (plane),
computed once; a patch is kept when at least 5% of its pixels are above it.

The filters use the image's intensities only; they do not use a label mask.

## Preparing multidimensional images and labels

Patching modes are 2D Y/X. For arrays with C/Z/T axes, prepare planes explicitly before patching (see
[`preprocessing.md`](preprocessing.md)). An image with more than one Z plane is refused: a Z projection
is a step of morphobricks-preprocessing. Here one frame of a time series is chosen:

```python
from cellpatcher import prepare_image_for_patching, prepare_labels_for_cell_patching

image_yx, image_axes = prepare_image_for_patching(
    image_series,
    "TYX",
    t_policy="select",
    t_index=0,
)

labels_yx, mask_axes = prepare_labels_for_cell_patching(  # one label layer: a mask is never picked by C index
    labels_series,
    "TYX",
    t_policy="select",
    t_index=0,
)
```

```python
image_rgb, image_axes = prepare_image_for_patching(
    image,
    "YX",
    channel_policy="repeat_to_rgb",
)
```

The helpers do not normalize: use the `common.normalization` settings, which normalize the patches with
the preprocessing brick's statistics and record the parameters ([Normalization](normalization.md)).

`repeat_to_rgb` is handy for DINO-style model inputs; CellPatcher itself still does not run DINO/Torch
inference.

## Patching every T frame

Use this when you want to run standard 2D patching on every T frame. `cell`, `grid`, `random`, and
`whole_fov` are Y/X patching modes, so first expand the series into 2D planes with
`iter_image_planes_for_patching` or `iter_cell_planes_for_patching`. This is explicit plane-by-plane
patching, not volumetric 3D patching.

Pass each plane's `metadata` as its `image_metadata` entry: its `t`/`z` indices are stamped onto every
patch (`t`, `z0`/`z1`) and are levels of `patch_id`. The `plane_id` string itself is not a `PatchRegion`
field; join it yourself if you need it (see [`preprocessing.md`](preprocessing.md)).

```python
from cellpatcher import iter_image_planes_for_patching, load_settings, run_patching, update_settings

planes = list(iter_image_planes_for_patching(image_series, "TYX", t_policy="all"))
images = [p.array for p in planes]

settings = update_settings(load_settings(), {"common": {"mode": "grid"}, "grid": {"tile_size": 128}})

result = run_patching(images, settings=settings, image_metadata=[{**p.metadata, "position_id": "fov1"} for p in planes])
```

```python
from cellpatcher import iter_cell_planes_for_patching, load_settings, run_patching

pairs = list(iter_cell_planes_for_patching(
    image_series,
    "TYX",
    labels_series,
    "TYX",
    t_policy="all",
))

images = [p.image for p in pairs]
labels_2d = [p.labels for p in pairs]

settings = load_settings(mode="cell")  # cell.patch_size = "auto": each patch sized to its object

result = run_patching(images, labels_2d, settings=settings, image_metadata=[{**p.metadata, "position_id": "fov1"} for p in pairs])
```

## Optional Torch dataset

Torch integration is optional. CellPatcher does not run DINO/Torch inference in core; this adapter only makes patch tensors easier to feed into user models.

- Import from `cellpatcher.torch_dataset`
- Dataset returns `C,H,W` tensors
- `tensor_config=PatchTensorConfig(scale_policy="none")` is required: `scale_policy` has no default, and an omitted one is a `TypeError` naming the choices
- `scale_policy="none"`, the only choice, keeps the values; normalize patches with the `common.normalization` settings
- `channel_policy` defaults to `"keep"`, the channels as exported; `"repeat_to_rgb"` repeats a single channel to three for RGB models, and each item records it (`channel_repeat`: 3 when repeated, else 1)
- Use your own transform for ImageNet/DINO normalization
- For a T series (a Z stack is refused), prepare planes first with `prepare_image_for_patching(...)`, `iter_image_planes_for_patching(...)`, or `iter_cell_planes_for_patching(...)`
- Keep `extra_metadata_by_image_id` values DataLoader-collate-friendly (for example strings, numbers, lists, or small dictionaries)

`PatchTorchDataset` cuts each patch lazily from the arrays. Give it the run's config, made from the
settings with `config_from_settings`:

```python
from torch.utils.data import DataLoader

from cellpatcher import load_settings, run_patching
from cellpatcher.settings import config_from_settings
from cellpatcher.torch_dataset import PatchTensorConfig, PatchTorchDataset

settings = load_settings(mode="cell")
result = run_patching(image, labels, settings=settings, image_metadata=[{"position_id": "fov1"}])

dataset = PatchTorchDataset(
    images=image,
    patches=result.patches,
    masks=labels,
    config=config_from_settings(settings),
    # RGB model: repeat a single channel to three; values as normalized by common.normalization.
    tensor_config=PatchTensorConfig(channel_policy="repeat_to_rgb", scale_policy="none"),
    transform=dinov2_transform,
)

loader = DataLoader(dataset, batch_size=64)
```

Per-plane metadata can be added to each item by image ID (`image_0000`, `image_0001`, ...: the image's
place in the run):

```python
from cellpatcher import iter_image_planes_for_patching

planes = list(iter_image_planes_for_patching(image_series, "TYX", t_policy="all"))
images = [p.array for p in planes]
plane_lookup = {
    f"image_{i:04d}": {"plane_id": p.plane_id, **p.metadata}
    for i, p in enumerate(planes)
}

dataset = PatchTorchDataset(
    images=images,
    patches=result.patches,  # the patches of run_patching(images, ...)
    image_axes=planes[0].axes,
    extra_metadata_by_image_id=plane_lookup,
    tensor_config=PatchTensorConfig(scale_policy="none"),
)
```

## Loading exported `.npy` patches with Torch

Use this pattern when patch extraction/export and model training/inference happen at different times or on different machines.

- Export with `common.export.image_format = "npy"`
- Load with `ExportedPatchTorchDataset`
- `.npy` is preferred over TIFF for Torch loading
- Apply model-specific normalization in your transform
- DINO/Torch inference is not included in CellPatcher core

```python
from cellpatcher import load_settings, run_folder, update_settings
from cellpatcher.torch_dataset import ExportedPatchTorchDataset, PatchTensorConfig

settings = update_settings(load_settings(), {
    "common": {"mode": "grid", "export": {"image_format": "npy"}},
    "grid": {"tile_size": 128},
})
result = run_folder("experiment_MorphoBricks_Preprocessing", settings=settings)

dataset = ExportedPatchTorchDataset(
    result.output / "patches.csv",
    axes="YX",  # the patches' axes: the output_axes column of patches.csv
    tensor_config=PatchTensorConfig(channel_policy="repeat_to_rgb", scale_policy="none"),
    transform=dinov2_transform,
)
```

`patches.csv` includes a `patch_file` column with the exact exported filename for every row, and
`ExportedPatchTorchDataset` uses it by default. The dataset refuses a `patches.csv` missing any column
CellPatcher writes (as `read_patch_table` does); rows whose `patch_file` is empty fall back to
reconstructing filenames from sanitized `patch_id` values. If your workflow uses custom filenames in a
different column, pass `filename_column` to use that instead. When multiple formats exist for a patch
and neither `patch_file` nor `filename_column` resolves it, pass `prefer_format="npy"` or
`prefer_format="tif"`; if no preference is given and multiple formats exist, a `ValueError` is raised.
Rows loaded from `patches.csv` are returned as strings in `sample["patch"]`; convert fields to numbers
if your downstream code needs typed values. A `patches.csv` with a `repeat` column (written before the
column was renamed `biological_repeat`) is refused: export the patches again.

## Patch geometry for other bricks: checks and execution windows

MorphoFeature hands CellPatcher's patches to the feature bricks as `bounds = (y0, y1, x0, x1)`:
half-open (`pixel_edge`; pixel `i` spans `[i, i+1)`) in the frame of the 2D plane they lie in, with
the plane's `(H, W)` shape. These pure helpers check and grow such rectangles; they read no pixel and
never convert a value.

- `check_patch_bounds(bounds, shape)` returns the rectangle as plain ints when it is four integers,
  non-empty and inside the plane, or raises `PatchBoundsError` (a `ValueError`). A region mask of
  the plane is checked by normalization's `morphobricks_normalization.regions.check_region(mask, shape,
  name=...)`.
- `check_patch_descriptors(name, descriptors, shape)` checks the descriptors of one patch set on one
  plane before anything is measured, as `cut_patch_set` returns them or as their `plain()` data, and
  raises `PatchSetError` (or the `error=` given) naming the first row refused and why:

  | Refused | Rule |
  | --- | --- |
  | A field missing | `patch_set`, `patch_id`, `mode`, `bounds`, `requested_bounds` and `patch_touches_image_border` are always there |
  | `patch_touches_image_border` | a boolean, true exactly when `bounds` reach an edge of the plane |
  | `object_touches_image_border`, `mask_fractions` | when given and not `None`: a boolean, and mask names to numbers from 0 to 1 |
  | The set's `name` empty, or `descriptors` a mapping or text | a name, and a sequence of patches |
  | A row of another set | `patch_set` is `name` |
  | `patch_id` empty, not text, or repeated | every patch of a set has its own; names that differ only in upper or lower case are the same |
  | An object twice, or a `label_id` in another mode | a `cell` set has each object once; the other modes have no objects |
  | `mode` unknown, or not the set's | `grid`, `random`, `cell`, `whole_fov` or `whole_fov_square`, one per set |
  | An identity field empty | `cell`: `object_set` and `label_id` (from 1); `whole_fov_square`: `parent_id` |
  | `bounds` | as `check_patch_bounds` |
  | `requested_bounds` | four integers that give `bounds` when clipped to the plane |

  Accepted: overlapping patches, patches of different sizes (clipped tiles), fields it does not know,
  and an empty list or tuple (a set sampled in an empty region). A `patches.csv` is checked by
  `read_patch_table`. On the window route the descriptor's `bounds` stay global, so pass the plane's
  shape (`context["window"]["plane_shape"]`), not the window's.
- `context_bounds(bounds, margin, shape)` gives the **execution window** of a patch: the patch grown by
  `margin = (my, mx)` pixels per axis, clipped at the plane edge (nothing is padded), as a frozen
  `WindowRecord`:

  | Field | Value |
  | --- | --- |
  | `context_bounds` | `(max(0, y0 - my), min(H, y1 + my), max(0, x0 - mx), min(W, x1 + mx))`, half-open, plane frame |
  | `origin` | `(y, x)` of the window in the plane: `(context_bounds[0], context_bounds[2])` |
  | `margin_requested` | `(my, my, mx, mx)` (top, bottom, left, right) |
  | `margin_clipped` | the margin kept per side; equal to the requested one except where the plane edge cuts it |
  | `local_interior` | the patch in window-local coordinates: `bounds` minus `origin` per axis |
  | `plane_shape` | `(height, width)` of the plane the window lies in |

  Every argument holds Python or NumPy integers: a float (even `1.0`) or boolean is a `TypeError`;
  a negative margin, a shape that is not positive, or bounds that are not a non-empty rectangle inside
  the plane are a `PatchBoundsError`. The patch keeps its global `bounds` and `patch_id`; a provider
  converts a window-local coordinate `l` back to the plane with `origin + l`.

```python
from cellpatcher import context_bounds

window = context_bounds((0, 256, 900, 1000), (67, 30), (300, 1000))
window.context_bounds    # (0, 300, 870, 1000)
window.origin            # (0, 870)
window.margin_requested  # (67, 67, 30, 30)
window.margin_clipped    # (0, 44, 30, 0): the top and right sides reach the plane edge
window.local_interior    # (0, 256, 30, 130)
# plane[0:300, 870:1000] is the window; window_array[0:256, 30:130] is the patch itself.
```

## Mask fractions from a mask read by windows

`run_patching(..., fraction_masks=[{name: mask}])` gives every patch the share of its rectangle in
each named mask's non-zero pixels (`mask_fractions`). A mask can be an array, or a
`WindowedMask`: a **mask window reader** with the plane's shape, so the mask is never held whole.
CellPatcher opens no file; the caller's reader does.

| Field | Value |
| --- | --- |
| `read` | `read((y0, y1, x0, x1)) -> ndarray`: the mask's pixels in that window, as a `(y1 - y0, x1 - x0)` array |
| `shape` | `(height, width)` of the plane: the image's Y/X shape |
| `dtype` | the pixel type of every window: boolean or integer; float refused |
| `memory_limit` | the most bytes one read may hold with its boolean foreground: `h * w * (itemsize + 1)` |

The bounds given to `read` are half-open `pixel_edge` bounds in the plane frame (Y before X, plain
ints). A float `dtype` is refused when the `WindowedMask` is made (`MASK_REGION_INVALID`, reason
`dtype`), and a window of another type or shape than declared is refused when read, never cast.

The patches' bounding box is cut into disjoint blocks under the limit (row bands, or pieces of a
row); a block no patch meets is not read, and of the others only the box of the patches' parts in
it is read. So each pixel is read **at most once per mask**, whatever the patches' overlap, and
pixels outside the patches' bounding box never are. Each patch's foreground count is the sum of its
parts' counts, so the fractions, the patches, their order and `patch_id` are bitwise those of the
same mask given as an array. `windowed_foreground_counts(mask, rectangles)` gives the counts alone.

```python
import numpy as np
from morphobricks_preprocessing import RunInputs

from cellpatcher import WindowedMask, load_settings, run_patching, update_settings

# A preprocessing run's mask, read by windows (RunInputs.read_mask_window, level 0).
run = RunInputs.open("experiment_MorphoBricks_Preprocessing")
fov = run.fovs()[0]
height, width = run.plane_shape(fov)
plan = run.mask_window_plan(fov, "tissue", bounds=(0, height, 0, width))
tissue = WindowedMask(
    read=lambda bounds: run.read_mask_window(fov, "tissue", t=0, z=0, bounds=bounds),
    shape=(height, width),
    dtype=plan.dtype,
    memory_limit=256 * 2**20,
)
settings = update_settings(load_settings(), {"common": {"mode": "grid"}, "grid": {"tile_size": 256}})
result = run_patching(
    [np.broadcast_to(np.uint8(0), (height, width))],  # only the shape is used
    settings=settings,
    image_metadata=[{"position_id": fov.key[3]}],
    fraction_masks=[{"tissue": tissue}],
)
```
