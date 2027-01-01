# Python examples

> See also: [Docs map](README.md) · [Patching modes](patching_modes.md) · [Time series and other axes](preprocessing.md) · [Configuration reference](configuration_reference.md)

| Route | Call | Input | Output |
| --- | --- | --- | --- |
| Files | `run_folder(run_folder, settings=...)` | A preprocessing run folder | An output folder: the [entry guide](../usage.md#your-first-analysis) |
| In memory | `run_patching(images, masks, settings=..., image_metadata=...)` | YX NumPy arrays | `result.patches` and `result.patch_arrays`; nothing written |

Both take the same settings. The blocks below run in order, from the first one.

## Patch arrays in memory

Every image needs an identity, a `position_id` or an `image_file`; an unnamed image is refused.

```python
import numpy as np
from cellpatcher import load_settings, run_patching, scan_cell_patch_size, update_settings

image = np.random.default_rng(0).integers(0, 4096, (512, 512), dtype=np.uint16)
image[:, 256:] //= 100  # the right half is dark background
labels = np.zeros((512, 512), dtype=np.uint16)  # 0 is background, each other integer one object
labels[60:140, 80:170] = 1
labels[250:320, 130:210] = 2
fov = [{"position_id": "fov1"}]
```

**One patch per cell**, of one size for the whole dataset, with the pixels outside the cell blanked:

```python
summary = scan_cell_patch_size(image_shapes=image.shape, labels_list=labels)
patch_size = summary.recommended_size("max")  # or "p95"; 0 when no object is included
settings = update_settings(load_settings(), {
    "common": {"mode": "cell", "extraction": {"output_size": 224}},
    "cell": {"patch_size": patch_size, "min_area": 5, "apply_mask": True},
})
result = run_patching(image, labels, settings=settings, image_metadata=fov)
print(patch_size, len(result.patches), result.patch_arrays[0].shape)  # 90 2 (224, 224)
```

**Random patches inside a region** (drawn with replacement):

```python
settings = update_settings(load_settings(), {
    "common": {"mode": "random"},
    "random": {"patch_size": 64, "n_patches": 16, "seed": 42},
})
result = run_patching(image, labels > 0, settings=settings, image_metadata=fov)
print(len(result.patches))  # 16
```

**Tiles, without the background ones**: a tile is kept when at least 5% of its pixels are above the image mean:

```python
settings = update_settings(load_settings(), {
    "common": {"mode": "grid", "filters": {"min_foreground_fraction": 0.05, "foreground_threshold": "mean"}},
    "grid": {"tile_size": 128},
})
result = run_patching(image, settings=settings, image_metadata=fov)
print(len(result.patches))  # 8 of 16
```

**The whole field, resized:**

```python
settings = update_settings(load_settings(), {"common": {"mode": "whole_fov", "extraction": {"output_size": 224}}})
result = run_patching(image, settings=settings, image_metadata=fov)
print(len(result.patches), result.patch_arrays[0].shape)  # 1 (224, 224)
```

## Other axes, and export from memory

`config=CellPatcherConfig(...)` replaces `settings=` only for what settings cannot express: arrays other than
YX, export from memory, and the table normalization scopes in memory. Giving both is a `TypeError`.

```python
from cellpatcher import CellConfig, CellPatcherConfig, CommonConfig, ExportConfig, ExtractionConfig

image_cyx = np.stack([image, image // 2])  # two channels
config = CellPatcherConfig(
    mode="cell",
    common=CommonConfig(image_axes="CYX", mask_axes="YX", output_dir="patches_out"),
    cell=CellConfig(patch_size=patch_size),
    extraction=ExtractionConfig(apply_mask=True, output_size=224),
    export=ExportConfig(enabled=True, image_format="npy"),
)
result = run_patching(image_cyx, labels, config=config, image_metadata=fov)
print(result.metadata_file)  # patches_out/patches.csv
```

## PyTorch

The optional adapter, `cellpatcher.torch_dataset`, gives patches as `C,H,W` tensors. CellPatcher runs no model:
map the channels and normalize for your model in `transform`, so that you can change them without patching again.

`PatchTensorConfig` needs an explicit `scale_policy`; `"none"`, which keeps the values, is the only one.
`channel_policy` is `"keep"` (default) or `"repeat_to_rgb"` (one channel to three, recorded in each item's
`channel_repeat`).

From exported files (`common.export.image_format = "npy"` is the better format for PyTorch):

```python
from torch.utils.data import DataLoader

from cellpatcher.torch_dataset import ExportedPatchTorchDataset, PatchTensorConfig

exported = ExportedPatchTorchDataset(
    "patches_out/patches.csv",
    axes="CYX",  # the output_axes column of patches.csv
    tensor_config=PatchTensorConfig(scale_policy="none"),
)
print(next(iter(DataLoader(exported, batch_size=2)))["image"].shape)  # torch.Size([2, 2, 224, 224])
```

From arrays, each patch cut when it is asked for. Give the config the patches were made with:

```python
from cellpatcher.settings import config_from_settings
from cellpatcher.torch_dataset import PatchTorchDataset

settings = load_settings(mode="cell")
result = run_patching(image, labels, settings=settings, image_metadata=fov)
live = PatchTorchDataset(
    images=image,
    patches=result.patches,
    masks=labels,
    config=config_from_settings(settings),
    tensor_config=PatchTensorConfig(channel_policy="repeat_to_rgb", scale_policy="none"),
)
print(live[0]["image"].shape, live[0]["channel_repeat"])  # torch.Size([3, 90, 90]) 3
```

- `extra_metadata_by_image_id={"image_0000": {...}}` adds metadata to the items of an image; keep the values
  collatable by `DataLoader`.
- `ExportedPatchTorchDataset` finds each file by the `patch_file` column, or by `filename_column`; without either,
  by the sanitized `patch_id`, and then `prefer_format` chooses between `npy` and `tif`. `sample["patch"]` holds
  the row's values as text.

## The image and mask pairs of a run

`validate_image_and_mask_folders` gives the pairing that the preprocessing run recorded, as
`{image path: mask path}`; `read_array` reads a TIFF or NPY file:

```python
from cellpatcher import read_array, validate_image_and_mask_folders

pairs = validate_image_and_mask_folders(
    image_folder_path="experiment",
    mask_folder_path="masks",
    preprocessing_run="experiment_MorphoBricks_Preprocessing",
    mask_type="cells",
)
image_path, mask_path = next(iter(pairs.items()))
print(read_array(image_path).shape, read_array(mask_path).shape)
```

## Patch geometry for other programs

These functions check and grow rectangles; they read no pixel and convert no value. Bounds are
`(y0, y1, x0, x1)`, half-open, in the frame of the 2D plane, whose shape is `(H, W)`.

- `check_patch_bounds(bounds, shape)` returns the rectangle as plain ints when it is four integers, non-empty and
  inside the plane, or raises `PatchBoundsError` (a `ValueError`). To check a region mask of the plane, use
  `morphobricks_normalization.regions.check_region(mask, shape, name=...)`.
- `reaches_over_edge(region, shape, margin=0)` says whether a cell's crop reaches over the edge of its image (`margin`:
  the pixels you added around the image before placing the crops), and `over_edge_texts(name, counts)` adds up such
  counts over images and returns one sentence per crop size.
- `check_patch_descriptors(name, descriptors, shape)` checks the patches of one set on one plane before anything
  is measured, as `cut_patch_set` returns them or as their `plain()` data. It raises `PatchSetError` (or the
  `error=` given) naming the first row refused and why:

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
  `WindowRecord` (Spec ADR 0004 EW4, EW5):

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
  the plane are a `PatchBoundsError`. The patch keeps its global `bounds` and `patch_id`; a window-local
  coordinate `l` is `origin + l` in the plane.

```python
from cellpatcher import context_bounds

window = context_bounds((0, 256, 900, 1000), (67, 30), (300, 1000))
assert window.context_bounds == (0, 300, 870, 1000)
assert window.origin == (0, 870)
assert window.margin_requested == (67, 67, 30, 30)
assert window.margin_clipped == (0, 44, 30, 0)  # the top and right sides reach the plane edge
assert window.local_interior == (0, 256, 30, 130)
# plane[0:300, 870:1000] is the window; window_array[0:256, 30:130] is the patch itself.
```

## Mask fractions from a mask read by windows

`run_patching(..., fraction_masks=[{name: mask}])` records the share of each patch inside each named mask
(`mask_fractions`). A mask is an array, or a `WindowedMask`: a reader of the mask's windows, so that the mask is
never held whole. CellPatcher opens no file; your reader does.

| Field | Value |
| --- | --- |
| `read` | `read((y0, y1, x0, x1)) -> ndarray`: the mask's pixels in that window, as a `(y1 - y0, x1 - x0)` array |
| `shape` | `(height, width)` of the plane: the image's Y/X shape |
| `dtype` | the pixel type of every window: boolean or integer; float refused (`MASK_REGION_INVALID`, reason `dtype`) |
| `memory_limit` | the most bytes one read may hold with its boolean foreground: `h * w * (itemsize + 1)` |

A window of another type or shape than declared is refused when read, never cast. The patches' bounding box is
cut into disjoint blocks under the limit, so each pixel is read at most once per mask and pixels outside that box
never are. The fractions, the patches, their order and `patch_id` are bitwise those of the same mask given as an
array. `windowed_foreground_counts(mask, rectangles)` gives the counts alone.

```python
from morphobricks_preprocessing import RunInputs

from cellpatcher import WindowedMask

run = RunInputs.open("experiment_MorphoBricks_Preprocessing")
fov_record = run.fovs()[0]
height, width = run.plane_shape(fov_record)
plan = run.mask_window_plan(fov_record, "tissue", bounds=(0, height, 0, width))
tissue = WindowedMask(
    read=lambda bounds: run.read_mask_window(fov_record, "tissue", t=0, z=0, bounds=bounds),
    shape=(height, width),
    dtype=plan.dtype,
    memory_limit=256 * 2**20,
)
settings = update_settings(load_settings(), {"common": {"mode": "grid"}, "grid": {"tile_size": 256}})
result = run_patching(
    [np.broadcast_to(np.uint8(0), (height, width))],  # only the shape is used
    settings=settings,
    image_metadata=[{"position_id": fov_record.key[3]}],
    fraction_masks=[{"tissue": tissue}],
)
print([round(p.mask_fractions["tissue"], 3) for p in result.patches])
```

## Other public names

All are imported from `cellpatcher`. Each docstring gives the full signature.

| Name | What it does |
| --- | --- |
| `GridConfig` | The settings of `grid` mode: tile size, overlap and partial tiles. |
| `MatchConfig` | Which of a run's masks to pair with the images: `mask_type` or `mask_id`. |
| `CellSegmentationStrategy` | The `cell` mode strategy: patches made from a label mask. |
| `scan_cell_objects` | One record per object of an image and label pair: size, area, border and whether it is kept. |
| `patch_array` | Rebuilds one patch's array from its source image. |
| `export_patches` | Writes patch files and, by default, `patches.csv`, `images.csv` and `positions.csv`. |
| `save_patch_array` | Writes one patch array as `.npy` or TIFF. |
| `load_exported_patch` | Loads the patch that one row of `patches.csv` names, normalized. |
| `RUN_CONFIG_FILENAME` | The name of the run record, `run_config.json`. |
| `load_plane_statistics` | Opens the preprocessing run that wrote a `plane_histograms.parquet`. |
| `select_axis_index` | Takes one plane of an axis. More than one Z plane is refused. |
| `project_axis` | Takes the first T or Z plane, or the max, mean or sum over C or T. It never takes a channel by position, and refuses more than one Z plane. |
