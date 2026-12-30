# Time series and other axes

> See also: [Docs map](README.md) · [Patching modes](patching_modes.md) · [Python examples](api_examples.md) · [Configuration reference](configuration_reference.md#common)

Every patch is a 2D Y/X region. CellPatcher never projects an axis, merges channels or changes intensities
unless you ask for it.

| Axis | What happens |
|---|---|
| Z | An image or mask with more than one Z plane is refused (`ZStackNotSupportedError`) on every route. Project or select first with `morphobricks-preprocessing convert --project`, which records it. One Z plane passes |
| T | On a run folder and in `run_patching`, set `common.t_policy`: `keep` (default: every time point stays in each patch), `all` (one patch per time point), `first` or `select` (with `t_index`) |
| C | Kept together, or one patch per channel with `common.extraction.split_channels`, by channel ID |

The settings are defined in the [configuration reference](configuration_reference.md#common), with how masks
follow the planes. The rest of this page is for arrays in memory whose axes are not YX: split them into planes
with the helpers below, or give `config=CellPatcherConfig(...)` with `common.image_axes`, because settings take
YX arrays only.

## Helpers for arrays in memory

| Helper | Gives |
|---|---|
| `prepare_image_for_patching` | One plane of an image, and its axes |
| `prepare_labels_for_cell_patching` | One YX label plane, and its axes |
| `iter_image_planes_for_patching` | Every plane of an image, for modes without masks |
| `iter_cell_planes_for_patching` | Every image plane with its label plane, for cell mode |

- `z_policy` and `t_policy` take `error` (default: an axis longer than 1 is an error), `first` and `select` (with
  `z_index`/`t_index`); the iterators also take `all`. Z>1 is refused under every policy.
- `channel_policy` of an image keeps the channels, projects them (`max`, `mean`) or repeats one to three
  (`repeat_to_rgb`). A channel is never chosen by its position.
- Labels must give one 2D plane with one layer: a mask of several layers is refused, never averaged or picked
  by position.
- The helpers do not normalize: use [`common.normalization`](normalization.md).

One frame of a time series:

```python
import numpy as np
from cellpatcher import prepare_image_for_patching, prepare_labels_for_cell_patching

image_series = np.random.default_rng(0).integers(0, 4096, (3, 256, 256), dtype=np.uint16)  # TYX
labels_series = np.zeros((3, 256, 256), dtype=np.uint16)
labels_series[:, 60:140, 80:170] = 1
labels_series[:, 150:220, 30:110] = 2

image_yx, image_axes = prepare_image_for_patching(image_series, "TYX", t_policy="select", t_index=0)
labels_yx, mask_axes = prepare_labels_for_cell_patching(labels_series, "TYX", t_policy="select", t_index=0)
image_rgb, rgb_axes = prepare_image_for_patching(image_yx, "YX", channel_policy="repeat_to_rgb")
```

Every frame, with its labels:

```python
from cellpatcher import iter_cell_planes_for_patching, load_settings, run_patching

pairs = list(iter_cell_planes_for_patching(image_series, "TYX", labels_series, "TYX", t_policy="all"))
result = run_patching(
    [p.image for p in pairs],
    [p.labels for p in pairs],
    settings=load_settings(mode="cell"),
    image_metadata=[{**p.metadata, "position_id": "P01"} for p in pairs],
)
print([(p.patch_id, p.t) for p in result.patches])
```

Without labels, use `iter_image_planes_for_patching(image_series, "TYX", t_policy="all")`; each item has
`array` instead of `image` and `labels`.

**Pass each plane's `metadata`.** Its `t`/`z`/`c` go to the patch's columns and into `patch_id`; without them,
the planes of one position give the same `patch_id` and the run is refused. All planes of one XY position are
one field of view, so give them the same `position_id`. `plane_id` is not a patch column: join it by image ID
(`image_0000`, `image_0001`, ... in the order given) if you need it.
