# Patching modes

> See also: [Docs map](README.md) · [Quick start](quick_start.md) · [Patching modes](patching_modes.md) · [API examples](api_examples.md) · [Preprocessing](preprocessing.md) · [Config reference](configuration_reference.md)

## Choosing a mode

| Mode | Use when | Needs masks? | Typical output |
|---|---|---|---|
| `cell` | You want one patch per segmented object/cell. | Yes | One patch per object/cell |
| `random` | You want fixed-size random controls or randomized coverage. | Optional | Fixed-size random patches |
| `grid` | You want deterministic image tiling. | No | Regular image tiles |
| `whole_fov` | You want one patch for each full field of view. | No | One patch covering the full image |

![CellPatcher patching modes](assets/patching_modes_overview.png)

The overview figure uses the bundled real TIFF fixture so you can compare every mode side by side.

## Important: patching modes generate 2D Y/X regions

`cell`, `random`, `grid`, and `whole_fov` all define how **2D `Y/X` regions** are generated.
If you want every T frame, expand the series first (a Z stack is refused, issue #83) with:

- `iter_image_planes_for_patching`
- `iter_cell_planes_for_patching`

Treat this as explicit plane-by-plane preprocessing, **not** true volumetric 3D patching. See `preprocessing.md`.

## Cell mode

Cell mode creates one patch per segmented object/cell. An **`instances`** mask is used as given: each
non-zero integer value is one object (an `instances` mask holding 0 and 1 is one object). CellPatcher labels no
mask (Spec ADR 0005). A mask the run's description declares **`binary`** has no object ids and is refused
(`A_MASK_NOT_INSTANCES`, from the run's resolver, before any pixel is read), unless the file run's request sets
`binary_mask_policy="connected_components"` explicitly (there is no default): the resolver records the conversion
(8-connected, fixed: two blobs touching at a corner are one object), preprocessing's `RunInputs.read_objects`
applies it, a warning shows it, and `run_config.json` copies the record under `mask_conversions`. A policy on a mask
that is not `binary` is the resolver's own `ValueError`; a conversion of a Z-stack is `A_VOLUME_NOT_SUPPORTED`.
In memory (`run_patching`, the object scan and `CellSegmentationStrategy` called directly) an object set is a plain
integer NumPy array, used as stored: a boolean, float or other array, a list or None is `A_MASK_NOT_INSTANCES`, and
`binary_mask_policy` is refused. Labels above the int32 maximum are refused.

> **An in-memory 0/1 mask is one object (decision D47, kept on 17 November 2026, issue #124).** An array in
> memory carries no representation, and its values cannot tell a region from instance labels, so CellPatcher
> takes every integer array as instance labels and never labels it: a 0/1 or 0/255 integer mask is **one**
> object, however many separate regions it has. A region such as a tissue mask passed to cell mode therefore
> gives one large patch, without a refusal. Pass instance labels (preprocessing's `label_binary` in memory, or its recorded
> `binary_to_instances` conversion), or use a described file run, where a mask declared `binary` is refused as
> objects unless `binary_mask_policy` is set. See `docs/plan.md` §13, D47.

Key parameters to know:

- `patch_size`
- `keep_border_objects` (settings file; the config's `exclude_border` is its inverse)
- `center_on`
- `min_area` / `max_area`
- `binary_mask_policy` (file runs only: the request field passed to the resolver)
- `mask_id` (file runs: the description's mask ID of the object set; `MatchConfig.mask_id`)
- `apply_mask` (`ExtractionConfig.apply_mask`)
- `mask_fill_value` (fill value used when `apply_mask=True`)
- `object_set` (the name in `patch_id`; `CommonConfig.object_set`)

In a settings file all of these are in `[cell]` (`cell.mask_id`, `cell.apply_mask`, ...).
- one label layer per mask: an in-memory label array may have a C axis of length 1 (named in `common.mask_axes`), and a mask of several layers is refused, never one layer chosen by its position (owner decision of 13 November 2026; `mask_channel` was removed). Mask files with a channel axis are refused: save one mask type per file, e.g. `<image>_cells.tif` and `<image>_nuclei.tif`
- labels must resolve to one 2D `YX` plane (use preprocessing helpers for C/Z/T labels)

Notes:

- `patch_size="auto"` is per-object adaptive sizing in `run_patching`; through the run folder (`cellpatcher.run_folder`, `cellpatcher run`, the notebook) it is one size fitted to the run's largest kept object (Spec ADR 0012 FP3).
- `scan_cell_patch_size(...)` gives dataset-level recommendations for a fixed patch size.
- `recommended_size("max")` returns the largest included bounding-box square size across the dataset — closest to legacy fixed-size behavior.
- `recommended_size("p95")` returns the 95th-percentile square size — often a practical compromise for model workflows.
- Other scan summaries are also available for tuning: `recommended_size("median")`, `recommended_size("mean")`, and `recommended_size("p90")`.
- `apply_mask=True` clears pixels outside the selected label before resize/export.

Common pitfalls:

- Wrong `image_axes` / `mask_axes`.
- Passing a binary mask: give instance labels in memory (a 0/1 integer array is one object, D47); in a file run declare it `binary` and set `binary_mask_policy="connected_components"` (whose computed labels are not the mask's values).
- Picking a global patch size without scanning first.
- Expecting border-touching objects with `keep_border_objects = false` (default; `exclude_border=True` in a config): it skips objects whose *bounding boxes* touch the image border, not patches.

### Cell mode figure

![Cell mode example](assets/cell_mode_apply_mask.png)

## Random mode

Random mode creates fixed-size random patches, with optional seeded reproducibility. With a seed, each image (plane) is
sampled from a seed derived from `random.seed` and its `position_id`/`t`/`z`/`c`, so its rectangles do not depend on
which other files are in the run.

- Optional `masks` can restrict sampling to allowed regions.
- Sampling is **with replacement**, so duplicate regions are possible.

Key parameters:

- `patch_size`
- `n_patches`
- `seed`
- optional sampling mask (`masks=...`) with `min_mask_fraction`: the least share of each patch in the mask. Unset (the default), any overlap is accepted; an explicit `0` means the mask excludes nothing and the rectangles are those without it

Common pitfalls:

- Very sparse masks can make valid sampling difficult.
- A sampling mask, like every region (fraction masks and `WindowedMask` too), is checked by normalization's
  `regions.check_region` (Spec ADR 0005 BM7): a 2-D integer or boolean NumPy array of the plane's shape, its
  non-zero pixels inside, never labelled. A float mask (a probability map) is refused with `MASK_REGION_INVALID`:
  threshold it first.
- An empty sampling mask (no non-zero pixel) gives that image no patch, never an error (Spec ADR 0005 BM8): with
  `min_mask_fraction` unset, `0` or `> 0` the image is listed in `images.csv` and `positions.csv` with the reason
  `empty_region`, and the other images of the run are patched as without it. An explicit `0` excludes nothing from a
  non-empty mask only (since v0.7.1; v0.7.0 drew an empty mask at `0` as no mask).
- If a non-empty sampling mask is too small or too sparse for `min_mask_fraction > 0`, random mode can fail after too many attempts to find valid patches (`SamplingExhaustedError`).
- No `seed` means non-deterministic outputs.
- Duplicate patches are valid behavior.

For C/Z/T data, patching modes are 2D Y/X; see `preprocessing.md`.

### Random mode figure

![Random mode example](assets/random_mode_example.png)

## Grid mode

Grid mode performs deterministic tiling across each image.

Key parameters:

- `tile_size`
- `overlap`
- `include_partial`
- `partial_mode` (`"flush"` default, or `"clipped"`)

Common pitfalls:

- `overlap` changes stride (higher overlap → more patches).
- `include_partial` controls edge coverage.
- With `include_partial=True`, the default `partial_mode="flush"` adds a full tile flush with the
  far edge next to the clipped edge tiles, so edge tiles overlap. `partial_mode="clipped"` keeps
  only the clipped edge tiles: with `overlap=0` the tiles cover every pixel exactly once.
- Large images and small tiles can produce many patches quickly.

For C/Z/T data, patching modes are 2D Y/X; see `preprocessing.md`.

### Grid mode figure

![Grid mode example](assets/grid_mode_example.png)

## Whole-FOV mode

Whole-FOV mode returns one region covering the entire image.

Great for:

- full-image export
- downstream workflows expecting one standardized resized image per field

You can still apply extraction/resizing/export settings.

Common pitfalls:

- Expecting multiple patches.
- Forgetting `output_size` when a fixed model input size is required.

For C/Z/T data, patching modes are 2D Y/X; see `preprocessing.md`.

### Whole-FOV figure

![Whole-FOV mode example](assets/whole_fov_example.png)

## Fixture visual context

These docs figures are derived from the same demo fixture image and labels:

![Fixture overview](assets/fixture_overview.png)

## Filtering, extraction, resizing, and export

Mode chooses **where** patches come from. The rest of the pipeline controls **what happens next**:

- `FilterConfig`: remove candidate regions by intensity/foreground criteria.
- `ExtractionConfig`: extract arrays, set `output_size`, set `pad_mode`, optionally `apply_mask` in cell mode.
- `ExportConfig`: write patch files (`image_format`) and optional metadata CSV.

Typical flow: generate regions → filter → extract → apply mask (cell mode only) → resize → export + metadata.

Note: iterator `metadata`/`plane_id` values are not automatically injected into `PatchRegion` fields or export CSV metadata.

## Practical recommendations

- For cell-centered model patches: scan first, choose `p95` or `max`, then resize.
- For exploratory QC: start with `whole_fov` or `grid`.
- For random controls: use `random` with an explicit `seed`.
- For DINO-like downstream modeling: use fixed-size resized outputs; inference itself is **not** part of CellPatcher core.


## Multidimensional stacks (Z/T) and preprocessing

Patching modes are 2D Y/X; for C/Z/T data, see `preprocessing.md`.

Use `prepare_image_for_patching(...)` / `prepare_labels_for_cell_patching(...)` for single-plane prep, or `iter_image_planes_for_patching(...)` / `iter_cell_planes_for_patching(...)` to iterate all planes. This is explicit preprocessing (not true volumetric 3D patching).
