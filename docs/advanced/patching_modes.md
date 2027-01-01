# Patching modes

> See also: [Docs map](README.md) · [Python examples](api_examples.md) · [Time series and other axes](preprocessing.md) · [Configuration reference](configuration_reference.md)

`common.mode` says where patches come from. Every mode makes 2D Y/X regions.

| Mode | Use when | Needs masks? | Gives |
|---|---|---|---|
| `cell` | You want one patch per segmented object | Yes | A square patch around each object, cut off at the image edge unless you [pad it](#one-size-for-every-patch) |
| `random` | You want a random sample or a control | Optional, to sample inside a region | Patches of one size, drawn with replacement |
| `grid` | You want to cover the image | No | Regular tiles |
| `whole_fov` | You want one patch per field of view | No | The full image, resized if you ask |

![CellPatcher patching modes](../assets/patching_modes_overview.png)

The figures come from the demo image and labels of `tests/fixtures`:

![Fixture overview](../assets/fixture_overview.png)

The mode only chooses the regions. The run then goes: generate regions → filter → extract → normalize → apply the
label mask (cell mode) → resize → export. Filters see raw values. Every setting, with its default, is in the
[configuration reference](configuration_reference.md); this page says how to choose and what goes wrong.

## Cell mode

Settings: [`[cell]`](configuration_reference.md#cell), [`[entry]`](configuration_reference.md#entry) and
`common.keep_border_objects`.

- **Size.** `cell.patch_size = "auto"` is one side for the whole run on a run folder, fitted to the largest object
  it keeps; in memory each patch is sized to its own object. A patch at the image edge is smaller
  ([below](#one-size-for-every-patch)). For one side in memory, scan first:
  `scan_cell_patch_size(...)` gives `recommended_size("max")` (every object fits) and `"p95"` (often a good
  compromise for models), `"p90"`, `"mean"` and `"median"`.
- **Border.** An object whose bounding box touches the image border gets no patch, unless
  `common.keep_border_objects = true`.
- **Masks are instance labels.** Each non-zero integer is one object, used as given. CellPatcher labels no mask.
  On a run folder, a mask described as `binary` is refused (`A_MASK_NOT_INSTANCES`) unless you set
  `entry.binary_mask_policy = "connected_components"`; blobs touching at a corner are then one object.
- **One layer per mask.** Save one mask type per file, e.g. `<image>_cells.tif` and `<image>_nuclei.tif`.

> **An in-memory 0/1 mask is one object** (decision D47). An array carries no description, and its values cannot
> tell a region from instance labels: a 0/1 or 0/255 integer mask is **one** object, however many separate regions
> it has. A tissue mask passed to cell mode therefore gives one large patch, without a refusal. Pass instance
> labels (preprocessing's `label_binary`), or patch a run folder.

![Cell mode example](../assets/cell_mode_apply_mask.png)

### One size for every patch

By default (`common.extraction.pad_mode = "clip"`) a patch that reaches over the edge of its image ends there: it is
smaller, often not square, and its object is not in the middle. In the
[example data](../usage.md#prepare-your-inputs) the fitted side is 176 pixels, and 124 of the 298 cell patches have
the full 176 x 176 pixels. A fixed `cell.patch_size` does not change this. When all must have one size, for
example to batch them for a model, choose in `[common.extraction]`:

| Setting | What you get | What it costs |
|---|---|---|
| `pad_mode = "constant"` | Every patch has the full side and the same scale, its object in the middle | The part outside the image is filled with `constant_values` (0): a model, or a mean over the patch, sees it |
| `output_size` alone | Every patch is resized to this size, without filled pixels | A patch cut off at the edge is resized by another factor, often stretched: do not compare cell size or shape |
| Both | One size and one scale, in the size your model takes | The filled part, and all pixels are interpolated |

To keep the scale of the cells, use `pad_mode = "constant"`, with `output_size` if the model needs another size.
In memory with `"auto"`, each patch has its own object's side: give a fixed `patch_size` too.

## Random mode

Settings: [`[random]`](configuration_reference.md#random).

- With a `seed` (default `0`), the rectangles depend on the image's identity, never on the other files of the run.
  `seed = None` gives other patches each time.
- **Sampling inside a mask.** On a run folder, name it with `common.matching.mask_type`; otherwise patches come
  from the whole image, even when the run has masks. In memory, give `masks`: a 2D integer or boolean array; a
  probability map is refused (`MASK_REGION_INVALID`), so threshold it first.
- `random.min_mask_fraction` is the least share of a patch inside the mask. Off: one pixel is enough.
- An empty mask gives that image no patch (reason `empty_region` in `images.csv`). A mask too small or too sparse
  for `n_patches` stops the run (`SamplingExhaustedError`).

![Random mode example](../assets/random_mode_example.png)

## Grid mode

Settings: [`[grid]`](configuration_reference.md#grid).

- `overlap` shortens the step between tiles, so it gives more patches. Large images and small tiles give very many.
- Whole tiles leave out the far edges. `include_partial = true` covers them: with `partial_mode = "flush"` the
  edge tiles overlap their neighbours; with `"clipped"` and `overlap = 0` every pixel is in exactly one tile.

![Grid mode example](../assets/grid_mode_example.png)

## Whole-FOV mode

Settings: [`[whole_fov]`](configuration_reference.md#whole_fov). Set `common.extraction.output_size` when a model
needs one input size. `square_cover = true` also adds the squares that cover each field of view.

![Whole-FOV mode example](../assets/whole_fov_example.png)
