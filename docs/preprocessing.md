# Multidimensional preprocessing (optional)

> See also: [Docs map](README.md) · [Quick start](quick_start.md) · [Patching modes](patching_modes.md) · [API examples](api_examples.md) · [Preprocessing](preprocessing.md) · [Config reference](configuration_reference.md)

CellPatcher generates 2D Y/X patch regions and works on 2-D planes only: an image or mask with more than one Z plane is refused (`ZStackNotSupportedError`), by every in-memory helper below too (`select_axis_index` and `project_axis` included). Reduce a Z stack to one plane first, with a [recorded projection step of morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing) (`convert --project`). A time series (T axis) can be selected from, or expanded into one 2D plane per frame, and the same patching mode runs on each plane.

**On a run folder** (`run_folder`, `cellpatcher run`, the notebook) **and in `run_patching`**, set the settings `common.z_policy`/`common.t_policy` instead of preparing the arrays yourself. Both take `keep` (the default), `all`, `first` or `select` (with `z_index`/`t_index`); an image with Z>1 is refused. T and Z are separate:

- **T (time):** `t_policy = "all"` patches every frame as its own plane, `"first"`/`"select"` one frame; `"keep"` keeps every frame in each patch.
- **Z (depth):** Z=1 (or no Z axis) passes, and `z_policy = "all"` names that one plane (`z000`). Z>1 is refused whatever `z_policy` says: CellPatcher combines no planes and selects none. There is no projection policy: `"max"`, `"mean"` and `"sum"` are refused (`z_policy must be one of ['keep', 'all', 'first', 'select']`).

Masks follow the image's planes or are shared (see the [settings reference](configuration_reference.md#common)). The helpers below are for in-memory workflows.

## Core idea

- Core patching modes (`cell`, `random`, `grid`, `whole_fov`) are 2D Y/X region generators.
- Preprocessing is explicit and optional.
- CellPatcher does **not** silently project Z/T, merge channels, or normalize intensities. To normalize
  patches, enable `common.normalization` (see [Normalization](normalization.md)).

## Quick policy matrix

| Data situation | Recommended helper | Why |
|---|---|---|
| 2D `YX` image | Use directly | Already compatible |
| Z stack, one projected image wanted | A recorded projection step in morphobricks-preprocessing, then patch the 2-D result | CellPatcher combines no Z planes |
| Time series, patch every frame | `iter_image_planes_for_patching(..., t_policy="all")` | One 2D workflow per frame |
| Multichannel image, keep all channels | A config with `image_axes="CYX"` or `"YXC"` | Preserves channel data |
| Label time series | `prepare_labels_for_cell_patching(..., t_policy="select", t_index=0)` | Labels must resolve to one `YX` plane with one layer |
| DINO-like RGB input | `prepare_image_for_patching(..., channel_policy="repeat_to_rgb")` | Explicit model-facing prep |

Labels may have a C axis of length 1, which is dropped; a mask of several layers is refused, never one layer
picked by position. In-memory arrays other than YX (such as `CYX`) need `config=CellPatcherConfig(...)` with
`common.image_axes`, because the settings take YX arrays only.

## Image preparation helpers

Use:

- `prepare_image_for_patching(...)`
- `iter_image_planes_for_patching(...)`

Typical tasks:

- select a single T plane (or name the one Z plane)
- keep the channels or project them (`channel_policy="max"`/`"mean"`); a channel is never selected by
  position (choose channels by ID with `extraction.split_channels`)
- repeat grayscale to RGB for model-facing workflows

The helpers do not normalize: use `common.normalization`, which uses the preprocessing brick's statistics at a
chosen scope and records the parameters.

## Label preparation helpers (cell mode)

Use:

- `prepare_labels_for_cell_patching(...)`
- `iter_cell_planes_for_patching(...)`

Rules:

- labels must resolve to one 2D `YX` plane for cell mode
- no silent label averaging/summing
- strict matching for T/Z when iterating `all` planes

The helpers' `z_policy` and `t_policy` take `"error"` (the default: an axis longer than one is an error),
`"first"` and `"select"` (with `z_index`/`t_index`); the iterators also take `"all"`. Any other value is
refused (`Unsupported z_policy: max`). Z>1 is refused under every policy (`ZStackNotSupportedError`): with one
Z plane, `"all"` yields that plane (`z000`). `t_policy="all"` expands every T frame.

## Common mistakes

- Expecting automatic Z projection inside `run_patching(...)`.
- Expecting true 3D patch generation from core modes.
- Passing multichannel labels without selecting a label channel/plane first.
- Not passing the iterator `metadata` as `image_metadata` (then the planes have no `t`/`z` and their `patch_id` values clash), or expecting `plane_id` in the patch table.
- Using normalized values for biological quantification without caution.

## Important limitation: no true 3D patching

CellPatcher does **not** generate volumetric 3D patches.
If you process stacks, helpers produce a sequence of 2D planes, and each plane goes through the normal 2D patching workflow.

## Example: patch every T frame (grid mode)

```python
from cellpatcher import iter_image_planes_for_patching, load_settings, run_patching, update_settings

planes = list(iter_image_planes_for_patching(image, "TYX", t_policy="all"))
images = [p.array for p in planes]

settings = update_settings(load_settings(), {"common": {"mode": "grid"}, "grid": {"tile_size": 128}})

result = run_patching(images, settings=settings, image_metadata=[{**p.metadata, "position_id": "fov1"} for p in planes])
```

## Example: cell mode over matched T frames

```python
from cellpatcher import iter_cell_planes_for_patching, load_settings, run_patching

pairs = list(iter_cell_planes_for_patching(
    image,
    "TYX",
    labels,
    "TYX",
    t_policy="all",
))

images = [p.image for p in pairs]
labels_2d = [p.labels for p in pairs]

settings = load_settings(mode="cell")  # cell.patch_size = "auto"

result = run_patching(images, labels_2d, settings=settings, image_metadata=[{**p.metadata, "position_id": "fov1"} for p in pairs])
```

## Keeping Z/T plane metadata with patch results

`iter_image_planes_for_patching` and `iter_cell_planes_for_patching` return `metadata` and `plane_id` on each
yielded item. When you pass a list of prepared planes into `run_patching`, image IDs are `image_0000`,
`image_0001`, ... (the place in the run).

Pass each plane's `metadata` as its `image_metadata` entry. Its `t`/`z`/`c` indices are stamped onto the
patch's `t`/`z0`/`z1`/`c` fields, and so into `patches.csv`, which is written from the same patches. They are
also levels of `patch_id`, which is built from the position and the plane, not from the image ID (see "Patch
identity" in [`configuration_reference.md`](configuration_reference.md)). Without them, planes with the same
`position_id` give the same `patch_id` and the run is refused.

```python
pairs = list(iter_cell_planes_for_patching(image, "TYX", labels, "TYX", t_policy="all"))

images = [p.image for p in pairs]
labels_2d = [p.labels for p in pairs]
image_metadata = [{**p.metadata, "position_id": "fov1"} for p in pairs]  # each metadata dict has "t" (and "z" for a Z axis of one plane)

result = run_patching(images, labels_2d, settings=load_settings(mode="cell"), image_metadata=image_metadata)

# result.patches[i].t / .z0 / .z1 reflect the metadata of the plane each patch came from.
```

The `plane_id` string itself is not a patch field. If you need it on each row, join it by image ID:

```python
plane_id_lookup = {f"image_{i:04d}": p.plane_id for i, p in enumerate(pairs)}
rows = [{**patch.to_dict(), "plane_id": plane_id_lookup.get(patch.image_id)} for patch in result.patches]
```

## Spatial position identity for downstream MorphoBricks analysis

When several prepared planes come from the same microscope XY position, they are
**one spatial FOV**, not one FOV per plane. Add the same `position_id` to every
plane's metadata before calling `run_patching`:

```python
planes = list(iter_image_planes_for_patching(image, "TYX", t_policy="all"))
image_metadata = [
    {**p.metadata, "position_id": "P01", "image_file": f"P01_{p.plane_id}.tif"}
    for p in planes
]
settings = update_settings(load_settings(), {"common": {"mode": "grid"}, "grid": {"tile_size": 64}})
result = run_patching([p.array for p in planes], settings=settings, image_metadata=image_metadata)
```

The exported rows then keep both:
- `position_id`: spatial sampling identity;
- `z0/z1`, `t`, `c`: within-position acquisition coordinates;
- `image_file`: source-file provenance.

This distinction is required by MorphoCoverage when asking how many spatial
positions were sampled.
