# Normalization contract

> See also: [Docs map](README.md) · [Normalization, how to choose](normalization.md) · [Settings](configuration_reference.md#commonnormalization) · [Decisions](../developer/plan.md)

The exact rules by which CellPatcher normalizes patches. The code cites them by section number. Changing a rule
needs the owner's approval ([AGENTS.md §8](../../AGENTS.md#8-when-to-ask-before-acting)); why each was chosen is in
the [decisions](../developer/plan.md).

The statistics themselves (histograms, pooling, the four methods) follow the normalization brick's
[contract](https://github.com/CellMigrationLab/morphobricks-normalization/blob/main/docs/advanced/contract.md)
§1.2.2, §1.2.3 and §1.2.4 and are computed by its package, never reimplemented here. "The table" below is the
run's `plane_histograms.parquet`.

## 1. Dependency

| Rule | Detail |
|---|---|
| Bricks | `morphobricks-preprocessing` and `morphobricks-normalization` are core dependencies, each pinned to the full commit of a release in `setup.py` and raised deliberately; normalization at the commit that preprocessing pins (owner decision D-h, `tests/test_dependency_pins.py`). The `zarr` extra installs `morphobricks-preprocessing[zarr]` at the same commit |
| Formats | The run is read through preprocessing's `RunInputs`, which reads only the run manifest and table versions that the pinned release writes. Any other is refused (`RUN_FOLDER_VERSION`), never converted. CellPatcher pins no version of its own |
| Imported from normalization | `fit`, `Parameters`, `NormalizationSettings`, `check_settings`, `scope_groups`, `group_key`, `group_name`, `compute_plane_histogram`, `make_plane_id`, `PlaneRecord`, and its `channels`, `regions`, `rgb` and `scope_words` helpers |
| Imported from preprocessing | `RunInputs` and the OME-Zarr reader |
| Missing pieces | What CellPatcher needs and belongs with these is added to the brick and imported |

## 2. Images and discovery

| Rule | Detail |
|---|---|
| Discovery | A file run patches the preprocessing run's images (`RunInputs.fovs()`), with the FOV keys the run recorded. CellPatcher discovers nothing. An image or mask that the run did not record is refused, never left out (`RUN_FOLDER_UNRECORDED`) |
| Experiment root | The images and masks are read where the run recorded them, or where `experiment_root` and `masks_root` say they are now. Relative paths are the run's |
| Image types | TIFF files, and OME-Zarr images (folders whose names end in `.zarr`), read from level 0 of their one image. A store with several images is an error |
| `source_relative_path` | The image's path under the experiment root, with `/` separators (`control/img.tif` for an image directly in `control/`; a linked image or folder keeps the link's path). Never built from `ConditionRepeatFolder.relative_folder`, which inserts `single` for missing levels |
| Labels | `condition`, `biological_repeat` and `technical_repeat` are the run's. They must equal the table's (§5) |

## 3. Planes

Patching is 2D. With normalization, every axis other than Y and X must end as one index per plane:

| Axis | Allowed | Not allowed |
|---|---|---|
| Z | One plane. Z>1 is refused under every `z_policy`, with or without normalization | `"keep"` over Z>1 |
| T | `t_policy="all"`, `"select"`, `"first"` | `"keep"` (the default) over T>1 |
| C | Channels kept together in one patch, or `split_channels` (`true`, or a list of channel IDs) | Merged (`channel_policy="max"`/`"mean"`) or repeated (`"repeat_to_rgb"`) channels from the preparation helpers |

At a table scope, merged or repeated channels are refused because they do not match their row (§5). At the patch
scope CellPatcher cannot see that an array in memory was merged before it was given.

Repeating a normalized grayscale patch to RGB stays possible in the torch adapters, which run after normalization.

**Plane identity.** A row of the table (schema version 6, Spec ADR 0008) is every channel of an image at one Z and
T. It is identified by `make_plane_id(source_relative_path, z=..., t=...)`, with `z0` as `z`; an axis the image
does not have, or has with length 1, has coordinate 0 (`control/img.tif::z=0,t=0`). A row without a patched
channel is a missing row. Messages name a channel's plane `<plane_id> c=<c>`.

**Memory.** CellPatcher needs each plane whole in memory. A plane over preprocessing's memory limit is an error,
even if preprocessing read it in blocks.

## 4. Masks

A file run reads the masks that its preprocessing run paired; `matching.mask_type` chooses the type. A mask is a
TIFF file or a label image in the image's own `.ome.zarr` (its type is its name).

- Label values are integers; an OME-NGFF label image is read at level 0.
- A mask's Z or T axis of the image's length follows the image's planes (one label plane per image plane). An axis
  it does not have, or of length 1, is shared by all planes. Any other length is an error.
- A channel axis is refused in a TIFF mask, and must have length 1 in a label image.

## 5. Preprocessing outputs and checks

| Input | Needed | Detail |
|---|---|---|
| `plane_histograms.parquet` | For the `biological_repeat`, `fov` and `plane` scopes | The run's own. In memory, the path in `normalization.plane_histograms` |
| `run_manifest.json` | With the table | The one next to it. `normalization.manifest` may only name that file (`not_the_run_output`) |
| The published description | Always (Spec ADR 0002 AR10) | A run without one is refused (`A_DESCRIPTION_REQUIRED`). At the `biological_repeat` scope each image's group is its `Fov.repeat_group` (ADR 0002 AR11 (3)); the derived `experiment_design.csv` is never read. An image without a group is `missing_repeat_group`; a condition and biological-repeat folder with two is `repeat_group_conflict`; an in-memory image whose condition and biological repeat no FOV has is `image_not_in_description`. Checked before any image is read |

Every failed check stops the run before any patch is normalized.

**Every patched plane:**

- a row with the same `plane_id` exists (images without any row are listed in one message);
- the row's `condition`, `biological_repeat`, `technical_repeat` and `position_id` equal CellPatcher's;
- `dtype` and `total_pixel_count` (Y × X) are equal;
- the plane's exact finite minimum and maximum equal `pixel_min` and `pixel_max`, and its
  finite pixel count equals `valid_pixel_count`.

**The run.** Any refusal of `RunInputs.open` stops the run, with preprocessing's `RUN_FOLDER_*` code and message
unchanged (Spec ADR 0007). The table and manifest must be the run's own files, unrenamed. Then:

- every image and mask is read through `RunInputs`, which checks the file's fingerprint again on every read;
- the run is opened once per CellPatcher call and kept for that call only (`cellpatcher.run_session`): the next call
  checks every image and mask again;
- the image type that the description declares (`Fov.image_type`: `rgb`, or `channels`, normalized as
  `"fluorescence"`) must equal `normalization.image_type` (`image_type_differs`, naming both), at every scope of a
  file run. The declared type wins: a setting never overrides it (N34).

## 6. Methods

| `normalization.method` | Function | Name written to `patches.csv` |
|---|---|---|
| `"minmax"` | `min_max` | `min-max` |
| `"percentile"` (default) | `percentile_range(low, high)` with `normalization.percentile`, default `(1.0, 99.8)` | `percentile 1-99.8` (with the chosen values) |
| `"zscore"` | `z_score` | `z-score` |
| `"robust_zscore"` | `robust_z_score` (MAD × 1.4826) | `robust z-score` |

Parameters are applied as `(pixels − offset) / scale` with the brick's `Parameters.apply`, per channel. The brick
never clips (N19); `normalization.clip` is applied by CellPatcher right after. Non-finite input pixels stay
non-finite. Parameters are **exact** when every pooled histogram has a zero representative error (integer images
with one bin per value), and histogram approximations otherwise (always for float images).

**RGB images.** With `normalization.image_type="rgb"` the images must have exactly three channels of an 8- or
16-bit integer type, checked before anything is fitted, and the only method is `"percentile"`: StarDist's
`csbdeep.utils.normalize(x, low, high, axis=(0, 1, 2))`. At every scope the R, G and B pixels of the group are
pooled into one histogram, giving one `offset = P(low)` and `scale = P(high) − P(low) + 1e−20` (linear
percentiles), applied with CSBDeep's float32 arithmetic (N33, N40, N48). The method is written as
`rgb percentile 1-99.8`. Because of the `1e−20` term, a group or patch without spread gives zeros instead of an
error.

## 7. Scopes

Each group uses its own parameters. Every channel has its own (except RGB, §6).

| Scope | Pooled planes, per channel | `normalization_group` |
|---|---|---|
| `"biological_repeat"` (default) | One repeat group: the same biological repeat in every condition, technical repeats merged, as the run's description pairs them (§5) | `<repeat group>` |
| `"fov"` | All Z and T planes of one image | `<source_relative_path>` |
| `"plane"` | One Z and T plane of one image | `<source_relative_path>::z=<z>,t=<t>` |
| `"patch"` | The patch's selected pixels (§8) | `<source_relative_path>::<patch_id>` |

- `normalization.pooling` (`biological_repeat` only): `"pixels"` (default) counts each pixel
  once; `"conditions"` weighs each condition of the repeat group equally.
- `biological_repeat` applies one rescaling per biological repeat, shared by its conditions,
  which reduces intensity differences between repeats but does not guarantee they vanish;
  differences between the conditions of a repeat are not rescaled away. A repeat group without images from some
  condition is normalized with the conditions it has, with the brick's `repeat_missing_conditions` warning.
- There is no condition or technical-repeat scope (N29).
- `normalization.per_time_point=True` adds `t` to the key; `::t=<t>` is appended to `normalization_group`.
- All rows of the group are pooled, including planes that were not patched.
- A group with no finite pixels, or whose parameters have zero or non-finite scale, is an error. It is found while
  patching, only for a group that a kept patch uses.
- A channel that only some planes of the group have is an error (`A_SCOPE_INCOMPLETE`), never fitted over part of
  the group, unless `normalization.partial_channels="planes_with_channel"`: then it is pooled over the planes that
  have it, and recorded. A file run checks this for every group it patches when the run is opened, before any image
  is read or file written.
- Images of different channel sets are normalized in one run, by channel ID; each patch keeps its image's own C
  order, and no channel is padded or dropped.

## 8. Patch scope

`normalization.patch_region` chooses the pixels of a patch-scope histogram, taken from the
plane before resizing:

| Value | Pixels | Modes |
|---|---|---|
| `"mask"` (default in `cell` mode) | The pixels of the patch's own label inside the patch | `cell` |
| `"bbox"` | All pixels of the label's bounding box in the plane, whatever the patch size | `cell` |
| `"patch"` (default in other modes) | All pixels of the patch | all |

- Padding pixels (`pad_mode="constant"`) are never used.
- The histogram uses `compute_plane_histogram` with its default bin count, so 8- and 16-bit
  images give exact parameters and float images approximations within half a bin.
- **Zero spread (decision D8):** a patch whose parameters have zero scale (for example an
  empty background tile, or for robust z-score a patch where more than half the pixels share
  one value), or whose region has no finite pixels, is discarded: it is dropped before
  extraction and never exported or delivered, and one warning lists every discarded patch and
  suggests another method, region or scope.
- With `image_type="rgb"`, the region selects the same pixels in R, G and B, pooled together
  (§6). An RGB patch without spread becomes zeros and is kept.

## 9. Pipeline order

generate regions → filter → extract → **normalize** → clip → apply mask → resize → export.

- Filters (`config.filters`) are evaluated on raw values.
- `extraction.mask_fill_value` is in normalized units; `NaN` is allowed.
- Resizing works on the float32 normalized values.
- Padding added by `pad_mode="constant"` is normalized like the raw value `constant_values`.

## 10. `patches.csv` columns

The columns are listed in the [configuration reference](configuration_reference.md#patchescsv). The rules:

- `source_relative_path` is filled whenever it is known, also without normalization. Without normalization the
  `normalization_*` columns are empty and there are no channel pairs.
- There is one `Normalization_Offset_<ID>`/`Normalization_Scale_<ID>` pair per channel ID held by any patch of the
  table, in sorted ID order (N41, N42, Spec ADR 0003 HV2), written by `Parameters.to_columns()` with full precision.
- A patch that keeps several channels fills their pairs, and its `c` is empty. A split-channel patch fills only its
  own pair, from the group's `Parameters.select([i])` (N46), so selecting channels never changes their values.
- `normalization_channels` holds the patch's channel IDs in its own C order; each channel is normalized with the
  pair of its ID, never by position.
- `<ID>` is the run description's ID of each C index, which must equal the table row's (`channel_id_mismatch`). In
  memory it is `image_metadata["channel_ids"]`, compared in the same way; at a table scope an image of more than one
  channel without them is refused (`channel_ids_required`). At the patch scope, an image without IDs gets `C<i>` by
  position, or `R`, `G`, `B` for RGB. An RGB patch fills three pairs with the same offset and scale.
- A row without `normalization_parameters_version` 2 is refused on load.

In memory, `PatchRegion.normalization_parameters` holds the brick's `Parameters`.

## 11. `run_config.json`

The keys are listed in the [configuration reference](configuration_reference.md#run_configjson). The rules:

- `normalization_inputs` identifies the table by its content digest, `plane_histograms_content_sha256` (Spec ADR
  0008 PQ6). No path is recorded there, because paths are machine-specific.
- At the `biological_repeat` scope it also records `description_sha256`, the description that the repeat groups
  come from.
- `normalization_settings` holds every setting of the normalization brick
  (`NormalizationSettings.to_settings()["common"]`).

## 12. Delivery

How to choose a mode is in the [normalization guide](normalization.md#getting-the-patches). The rules:

- All modes give identical arrays for the same configuration: normalized files, raw files normalized on load, eager
  (`common.extract_arrays=True`) and lazy (`iter_patch_arrays`, `iter_run_patch_arrays`, `PatchTorchDataset`).
  Normalized arrays are float32.
- Raw files (`export_values="raw"`) keep the source dtype when a patch is only cropped, and are float32 when it is
  resized or masked; then they give the delivered patch up to float32 rounding.
- Eager delivery estimates its memory first and stops above `normalization.memory_limit`,
  suggesting the lazy iterator.
- Loading raw files normalizes with the row's parameter columns and never recomputes them. They are read with the
  settings of the row's `run_config.json`; a row whose `normalization_scope` differs is refused.
- The torch adapters never rescale or repeat a channel unless asked: `PatchTensorConfig.scale_policy` has no default
  (an omitted one is a `TypeError`; `"none"` is the only choice), and `channel_policy` defaults to `"keep"` (owner
  decision of 2026-11-02).

## 13. Configuration

The settings, with their defaults and allowed values, are in the
[configuration reference](configuration_reference.md#commonnormalization). `NormalizationConfig` has four more
fields, which are facts of a run and never settings:

| Field | Default | Meaning |
|---|---|---|
| `plane_histograms` | `None` | In memory: the path of the run's `plane_histograms.parquet` (§5) |
| `manifest` | `None` | In memory: the run's `run_manifest.json`; `None` uses the one next to the table |
| `experiment_root`, `masks_root` | `None` | `run_patching` only: where a moved experiment and its masks are now. Refused by a file run, which takes them as arguments of `run_folder` |

## 14. Validation

Every message says what happened in plain language, lists the affected paths or patches, and suggests an action.

| Severity | Situations |
|---|---|
| Error (run blocked) | No table at a table scope (biological_repeat, fov, plane); a run `RunInputs` refuses, or a table or manifest other than the run's own (§5); any check of §5 failing; an unknown scope (§7); an `image_type` other than the declared one, `"rgb"` with a method other than `"percentile"` or with `split_channels`, or `"rgb"` images that are not three 8- or 16-bit channels (§5, §6); a plane over the memory limit (§3); a `"mask"` or `"bbox"` region outside `cell` mode; zero or non-finite scale, or no finite pixels, for a group; a partial channel (§7); eager delivery over the memory limit; OME-Zarr input without the `zarr` extra |
| Warning (run continues) | Patches discarded without spread or finite pixels (§8, D8); approximate parameters; group statistics include background pixels (once per run); the `biological_repeat` scope (one rescaling per biological repeat, shared by its conditions, reduces intensity differences between repeats but does not guarantee they vanish); a repeat group without images from some condition |
