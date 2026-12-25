# Normalization Contract (Milestone 0)

> See also: [Docs map](README.md) · [Plan](../developer/plan.md) · [Preprocessing](preprocessing.md) · [Config reference](configuration_reference.md)

This document fixes the rules for normalizing patches with the statistics of the MorphoBricks
preprocessing brick. It is the reference for Milestones 1–5 of the [plan](../developer/plan.md), which
records why each rule was chosen (decisions D1–D16). Changing a rule after it is implemented
needs owner approval (AGENTS.md §8).

**Status: implemented (Milestones 1–5).** Milestone 1
added the `preprocessing` extra (§1), the `source_relative_path` field and column (§2, §10),
and `cellpatcher.statistics`, which loads the preprocessing outputs and runs the checks of
§5; the pipeline uses them from Milestone 3. Milestone 2 added OME-Zarr images (§2), the Z/T
plane policies with plane-by-plane reading (§3, except the blocks under normalization, which
need `NormalizationConfig` from Milestone 3), and OME-NGFF label masks (§4). Milestone 3 added `config.normalization` and the
normalization step (§6–§9, §14, the §3 blocks), and, by owner decision, the `patches.csv`
columns and `run_config.json` records of §10–§11. Milestone 4 added `export_values`,
`memory_limit` and the delivery modes of §12 (`cellpatcher.delivery`, the torch adapters).
Milestone 5 decided D8 (§8), added the normalization step to `CellPatcher.ipynb` and the user
guide [normalization.md](normalization.md).

| Section | Implemented in |
|---|---|
| 1. Dependency | Milestone 1 |
| 2. Images and discovery | Milestones 1–2 |
| 3. Planes | Milestone 2 |
| 4. Masks | Milestone 2 |
| 5. Preprocessing outputs and checks | Milestone 1 |
| 6. Methods | Milestone 3 |
| 7. Scopes | Milestone 3 |
| 8. Patch scope | Milestone 3 |
| 9. Pipeline order | Milestone 3 |
| 10. `patches.csv` columns | Milestone 3 (moved from 4) |
| 11. `run_config.json` | Milestone 3 (moved from 4) |
| 12. Delivery | Milestone 4 |
| 13. Configuration | Milestones 1–4 |
| 14. Validation | Milestones 1–4 |
| 15. Deprecations | Milestone 3 |

The statistics themselves (histograms, pooling, the four methods) follow the preprocessing
brick's
[contract](https://github.com/CellMigrationLab/morphobricks-normalization/blob/main/docs/advanced/contract.md)
§1.2.2, §1.2.3 and §1.2.4 (the preprocessing contract's §3-§7 only point to it), and are computed by its package, never reimplemented here.

## 1. Dependency

| Rule | Detail |
|---|---|
| Dependencies | `morphobricks-preprocessing` (the commit `4f77b36` of the alpha v0.12.0a2, with normalization's commit `de3e2a9` of the alpha v0.13.0a1 (pin set P), each replaced by its tag at release; before, the v0.11.3 commit `79c1ea6` with normalization's v0.12.1 commit `5587318`; before, the v0.11.0 commit `574f4ab` with normalization's v0.12.0 commit `b861476`; `v0.10.0` since CellPatcher v0.10.0, run manifest version 6 and schema 6 plane histograms; `v0.9.1` in v0.9.1, a patch release with no format change and the same normalization pin; `v0.9.0` in v0.9.0; `v0.8.0` in v0.8.1, lazy windows and `imagecodecs` required, no format change; `v0.7.0` in v0.8.0, `RunStoppedError`; `v0.6.1` in v0.7.1; `v0.6.0` in v0.7.0, Spec ADR 0005 steps 2 and 2b; `v0.5.6` in v0.6.2; `v0.5.5` in v0.6.1; `v0.5.3` in v0.6.0; `v0.5.2` in v0.5.0; `v0.5.1` in v0.4.0; `v0.5.0` in v0.3.0; `v0.4.0` in v0.2.0, `v0.4.0rc5` in v0.2.0rc3, `v0.4.0rc4` in v0.2.0rc2, `v0.4.0rc2` in v0.2.0rc1) and `morphobricks-normalization` (`v0.10.0` since CellPatcher v0.10.0, the tag preprocessing v0.10.0 pins: schema 6 plane histograms, Spec ADR 0008, and the shared scope words and settings module of ADR 0011; `v0.8.0` since CellPatcher v0.9.0, additive: `time_series` and an underflow fix, the tag the next preprocessing release pins; `v0.7.1` in CellPatcher v0.8.0 and v0.8.1, the tag preprocessing v0.7.0 and v0.8.0 pin; `v0.7.0` in CellPatcher v0.7.0 and v0.7.1, the tag preprocessing v0.6.0 and v0.6.1 pin; `v0.6.1` in CellPatcher v0.6.1 and v0.6.2, the tag preprocessing v0.5.5 and v0.5.6 pin; `v0.6.0` in CellPatcher v0.6.0, the tag preprocessing v0.5.3 pins; `v0.5.0` in CellPatcher v0.5.0, the tag preprocessing v0.5.2 pins; `v0.4.0` in CellPatcher v0.4.0, the tag preprocessing v0.5.1 pins; `v0.3.4` in v0.2.0 and v0.3.0: the tag preprocessing `v0.5.0` pins; `v0.3.3` in v0.2.0rc3, `v0.3.2` before) are core dependencies, pinned to tags in `setup.py`; normalization at the tag the preprocessing tag pins (owner decision D-h, checked by `tests/test_dependency_pins.py`). The `zarr` extra (`pip install "cellpatcher[zarr]"`, formerly `preprocessing`) installs `morphobricks-preprocessing[zarr]` at the same tag, for OME-Zarr images. Histograms, the plane table, plane IDs, pooling and normalization parameters, which moved to the normalization brick, are imported from `morphobricks_normalization`. |
| Version | Installed from GitHub at a pinned commit or tag, recorded in `setup.py` and raised deliberately. |
| Formats | Since v0.2.0 (CP-1) the preprocessing run is read through the brick's `RunInputs` (its design v0.4 §6), which needs `run_manifest.json` manifest version `2` (preprocessing v0.4), or `3` for a run with the brick's `--verify-content` (preprocessing v0.4.0rc5, CellPatcher v0.2.0rc3), or `4` for a described run (preprocessing v0.5.0, CellPatcher v0.3.0, which refuses a run without a published description: `A_DESCRIPTION_REQUIRED`); since preprocessing v0.5.1 only `4` is read, since preprocessing v0.5.2 (the W3 pins) only `5`, whose file entries record their `channel_ids`, since preprocessing v0.10.0 (CellPatcher v0.10.0) only `6`, since preprocessing v0.11.0 versions `7` (closed and complete: a run with an unknown or missing key is refused), `6` and `5`, and since preprocessing v0.12.0a1 also `8` (the version it writes: `7` with the content SHA-256 of each mask) (any other manifest is refused, `RUN_FOLDER_VERSION` since Spec ADR 0007, never converted) and `RunInputs.open` itself refuses a run without a description, and the `plane_histograms.parquet` version that brick reads; CellPatcher pins no version of its own. Any run `RunInputs` refuses is an error. |
| Needed for | Normalization (every scope), OME-Zarr images and labels, and plane-by-plane image reading. |
| Without it | Required: both bricks are core dependencies. Only OME-Zarr input needs the `zarr` extra; without it such a run stops with `zarr_extra_missing`. |
| Imported | From normalization: `fit`, `Parameters`, `NormalizationSettings`, `check_settings`, `scope_groups`, `group_key`, `group_name`, `compute_plane_histogram`, `make_plane_id`, `PlaneRecord` (and its `channels`, `regions`, `rgb`, `scope_words` helpers); from preprocessing: `RunInputs` and the OME-Zarr reader (`zarr_input`). |
| Missing pieces | Functionality CellPatcher needs that belongs with these (for example reading OME-Zarr label images) is added to the preprocessing package and imported. |

## 2. Images and discovery

| Rule | Detail |
|---|---|
| Discovery | Since v0.2.0 (CP-2a) folder and tree runs patch the preprocessing run's images (`RunInputs.fovs()`), with their FOV keys as the run recorded them; CellPatcher discovers nothing for them (design v0.4 §6). An image or mask in the experiment that the run did not record (for example added after it) is refused, never left out: since preprocessing v0.4.0rc2 `RunInputs.open` refuses the run (`UnrecordedFilesError`, `RUN_FOLDER_UNRECORDED`), passed on unchanged (Spec ADR 0007; reported as `unrecorded_files` before the owner decision of 1 December 2026). Before, CellPatcher discovered images with its own folder rules and the manifest never decided which were patched. |
| Experiment root | The folder given to CellPatcher as image root is where the preprocessed experiment is now: the run is opened with it (`RunInputs.open(experiment_root=...)`, and the masks folder with `masks_root`), so an experiment moved or copied since the run is checked and read there. Relative paths are the run's. |
| Image types | TIFF files (`.tif`, `.tiff`, any case) and, with the extra, OME-Zarr images: folders whose names end in `.zarr`, read from level 0 of their first image. A store with several images is an error, as in preprocessing. |
| OME-Zarr copies | Copies written by the preprocessing brick (`<output>/ome_zarr/...`) are not read; CellPatcher reads the source images. |
| `source_relative_path` | The image's path relative to the experiment root, with `/` separators, from its real location in the tree (`control/img.tif` for an image directly in `control/`; a linked image or folder keeps the link's path under the root, as the brick records it when it walks the tree). Never built from `ConditionRepeatFolder.relative_folder`, which inserts `single` for missing levels. |
| Labels | `condition`, `biological_repeat` and `technical_repeat` are the preprocessing run's FOV keys (`RunInputs.fovs()`). For images both bricks accept, they equal the CSV's labels; a difference is an error (§5). |

## 3. Planes

Patching is 2D. With normalization enabled, every axis other than Y and X must end as one
index per plane:

| Axis | Allowed | Blocked under normalization |
|---|---|---|
| Z | Z=1 only: the one plane passes (`z_policy="all"` names it `z000`, `"select"`/`"first"` pick it; `"max"`, `"mean"` and `"sum"` are not policies and are refused). Z>1 is refused under every `z_policy` (`ZStackNotSupportedError`, issue #83): project or select first with `convert --project` in morphobricks-preprocessing | `"keep"` over Z>1 (all slices in one patch) |
| T | `t_policy="all"`, `"select"`, `"first"` | `"keep"` (all time points in one patch, the default) |
| C | `split_channels=True` (one patch per channel) or a list of canonical channel IDs (one patch per named channel; never by position), or channels kept together in one patch | `channel_policy="max"`/`"mean"` (merged channels) and `"repeat_to_rgb"` in the preparation helpers |

Repeating a normalized grayscale patch to RGB stays available in the torch adapters
(`PatchTensorConfig.channel_policy="repeat_to_rgb"`, only when named since v0.2.0, recorded per
item as `channel_repeat`), which run after normalization.

**Plane identity.** A row of `plane_histograms.parquet` (schema version 6, Spec ADR 0008) is an XYC plane: every
channel of an image at one Z and T, each channel's histogram in its own columns. It is
identified by `make_plane_id(source_relative_path, z=..., t=...)`, with CellPatcher's `z0` as
`z`. Both bricks always write both coordinates: an axis the image does not have, or has with
length 1, has coordinate 0 (`control/img.tif::z=0,t=0` for a 2D image), so the same plane has
the same `plane_id` whether or not its file or CellPatcher's axes include the axis. A channel
`c` is found inside its row; a row without that channel is a missing row. A patch that keeps
several channels belongs to one plane per channel, `c = 0 … C−1`, all in one row; messages
name them `<plane_id> c=<c>`.

**Memory.** CellPatcher needs each plane whole in memory to patch it. A plane larger than the
memory limit is an error, even if the preprocessing brick read it in blocks.

## 4. Masks

Since v0.2.0 folder and tree runs read the masks their preprocessing run paired (a label
image's type is its name, chosen with `matching.mask_type`); `common.mask_source` and
`mask_label_name`, which selected the source below before v0.2.0, were removed in CP-2b. The
rules below are the ones the preprocessing run applies.

Before v0.2.0, `common.mask_source` selected where masks come from:

| Value | Masks | Matching |
|---|---|---|
| `"tiff_tree"` (default) | TIFF files in a separate tree mirroring the image tree (`masks/<condition>/<biological_repeat>[/<technical_repeat>]/`), as today | The preprocessing brick's pairing (`find_masks`; `config.matching.mask_type`, issue #45); works for TIFF and OME-Zarr images |
| `"ngff_labels"` | Label images inside the image's own `.ome.zarr`, in its `labels/` group (OME-NGFF 0.4 and 0.5) | By name: `common.mask_label_name` |

Rules for `"ngff_labels"`:

- The `labels` group's metadata lists the available label images; `mask_label_name` must be
  one of them. If the image has exactly one, it may be left `None`.
- Label values are integers (OME-NGFF requires it); level 0 is read.
- Each label dimension equals the image's or has length 1. The channel dimension, when
  present, must have length 1.
- A label dimension equal to the image's Z or T follows the image's planes (one label plane
  per image plane); a dimension of length 1 is shared by all planes along that axis.
- Only images given as OME-Zarr can use `"ngff_labels"`.

## 5. Preprocessing outputs and checks

| Input | Required | Detail |
|---|---|---|
| `plane_histograms.parquet` | For the `biological_repeat`, `fov` and `plane` scopes | Path given in `normalization.plane_histograms`. Not needed for the `patch` scope. |
| `run_manifest.json` | With the CSV (since v0.2.0) | The one next to the CSV, in the run's output folder. `normalization.manifest` may only name that file (`not_the_run_output`). |
| The run's published description | Always (every run is described; Spec ADR 0002 AR10) | A run whose manifest records no description is refused when it is opened (`A_DESCRIPTION_REQUIRED`). For the `biological_repeat` scope each image's repeat group is its `Fov.repeat_group`, read through `RunInputs` (owner decision of 2026-11-10, Spec ADR 0002 AR11 (3)); an image without one is `missing_repeat_group`, a condition and biological-repeat folder whose images name two repeat groups is `repeat_group_conflict`, and an in-memory image whose condition and biological repeat no FOV of the run has is `image_not_in_description`. Checked before any image is read. The derived `experiment_design.csv` is an output of preprocessing and never read back; `normalization.experiment_design` was removed. |

Checks before any patch is normalized; every failure blocks the run:

**Always (with the CSV):** for every plane CellPatcher patches:

- a row with the same `plane_id` exists;
- the row's `condition`, `biological_repeat` and `technical_repeat` equal CellPatcher's;
- `dtype` and `total_pixel_count` (Y × X) are equal;
- the plane's exact finite minimum and maximum equal `pixel_min` and `pixel_max`, and its
  finite pixel count equals `valid_pixel_count`.

An image without any row in the CSV is reported with all such images in one message (in a
file run every image is the run's, so this means a row the run did not write).

**The run (since v0.2.0):** the table's folder is opened with the preprocessing brick's
`RunInputs.open`, and any refusal stops the run, passed on with preprocessing's `RUN_FOLDER_*`
code and message unchanged (Spec ADR 0007): no manifest (`RUN_FOLDER_NOT_A_RUN`), a manifest
of another version (`RUN_FOLDER_VERSION`), a table or design whose SHA-256 is not the manifest's, an
image or mask of the run changed or missing (`RUN_FOLDER_STALE`, or `RUN_FOLDER_MOVED` when none
is), where CellPatcher was given the experiment (since CP-2a
a file run opens the run with its image root and masks folder; in-memory runs and
`load_plane_statistics` without `experiment_root` open it where the run recorded it). The
CSV and manifest must be the run's own files, unrenamed (`not_the_run_output`). Then:

- a file run reads every image and mask through `RunInputs` (`read_plane`, `read_mask`), which
  checks each file's fingerprint again on every read, in the roles the run recorded (before
  CP-2a: the patched images' size, time and declared axes were checked with `check_sources`);
- the run is opened once per CellPatcher call and kept for that call only
  (`cellpatcher.run_session`): the next call checks every image and mask again, patched or
  not (before CP-2a an opened run was cached for the session, keyed on the table and manifest);
- the image type each image's unit declares in the run's description (`Fov.image_type`:
  `rgb`, or `channels`, an ordinary channel image normalized per channel as `"fluorescence"`)
  equals `normalization.image_type` (otherwise `image_type_differs`, naming both, checked
  before any image is read, at every scope of a file run; CP-4, P24). The declared type wins:
  a setting never overrides it (normalization brick decision N34; before CP-4 the manifest's
  run-wide type was compared, and a run that recorded none left the choice to the setting).

## 6. Methods

| `normalization.method` | Preprocessing function | Name written to `patches.csv` |
|---|---|---|
| `"minmax"` | `min_max` | `min-max` |
| `"percentile"` (default) | `percentile_range(low, high)` with `normalization.percentile`, default `(1.0, 99.8)` | `percentile 1-99.8` (with the chosen values) |
| `"zscore"` | `z_score` | `z-score` |
| `"robust_zscore"` | `robust_z_score` (MAD × 1.4826) | `robust z-score` |

Applying parameters computes `(pixels − offset) / scale` with
the brick's `Parameters.apply`, per channel. There is no clipping.
Non-finite input pixels stay non-finite. Parameters are **exact** when every pooled histogram
has a zero representative error (`PooledHistogram.max_representative_error == 0`: integer
images with one bin per value), and histogram approximations otherwise (always for float
images).

**RGB images (follow-up C3).** With `normalization.image_type="rgb"` the images must have
exactly three channels of an 8- or 16-bit integer type, checked before any parameters are
fitted, and the only method is `"percentile"`: StarDist's
`csbdeep.utils.normalize(x, low, high, axis=(0, 1, 2))`. At every scope the R, G and B pixels of
the group are pooled together into one histogram, giving one shared `offset = P(low)` and
`scale = P(high) − P(low) + 1e−20` (linear percentiles), applied to the three channels with
CSBDeep's float32 arithmetic (normalization brick N33, N40, N48). The method is written as
`rgb percentile 1-99.8`. Because of the `1e−20` term, a group or patch without spread gives
zeros instead of an error. `normalization.clip` still applies afterwards.

## 7. Scopes

`normalization.scope` chooses which pixels the parameters come from. Each group uses its own
parameters, always per channel.

| Scope | Pooled planes, per channel | From | `normalization_group` |
|---|---|---|---|
| `"biological_repeat"` (default since v0.10.0) | One repeat group: the same biological repeat in every condition, technical repeats merged, as the run's description pairs them (`Fov.repeat_group`, §5) | CSV rows, the normalization brick's `scope_groups(records, settings, repeat_groups)` | `<repeat group>` |
| `"fov"` (`"image"` before v0.10.0, still read as `"fov"`) | All Z and T planes of one image | `scope_groups(records, settings)` | `<source_relative_path>` |
| `"plane"` | One Z and T plane of one image | `scope_groups(records, settings)` | the brick's plane group, `<source_relative_path>::z=<z>,t=<t>` |
| `"patch"` | The patch's selected pixels (§8) | the brick's `fit` on the pixels | `<source_relative_path>::<patch_id>` |

- Every channel has its own parameters (the brick's `fit`), so channels never share them.
- `normalization.pooling` (`biological_repeat` only): `"pixels"` (default) counts each pixel
  once; `"conditions"` weighs each condition of the repeat group equally.
- `biological_repeat` applies one rescaling per biological repeat, shared by its conditions,
  which reduces intensity differences between repeats but does not guarantee they vanish;
  differences between the conditions of a repeat are not rescaled away; a repeat group without images from some condition is
  normalized with the conditions it has, with the brick's `repeat_missing_conditions` warning.
- The `condition` and `technical_repeat` scopes were removed on 2026-10-28, without a
  deprecation period (normalization brick N29): a configuration or `run_config.json` naming
  them is refused. Since the compatibility sweep, raw patches exported with them are refused on
  load too (the normalization brick refuses a removed scope since v0.3.3, and CellPatcher no
  longer re-labels such rows as image scope): run CellPatcher again. Until then `biological_repeat` meant one group per condition and
  repeat, named `<condition>/<biological_repeat>`.
- `normalization.per_time_point=True` adds `t` to the key; `::t=<t>` is appended to
  `normalization_group`.
- All CSV rows of the group are pooled, including planes of the same images that were not
  patched (for example Z slices without cells).
- A group with no finite pixels, or whose parameters have zero or non-finite scale, is an
  error (normalization contract §1.2.4), and so is a channel only some planes of the group
  have (`A_SCOPE_INCOMPLETE`; never fitted over part of the group), unless the user opts in with
  `normalization.partial_channels="planes_with_channel"` (the normalization brick's choice: the channel
  is pooled over the group's planes that have it; recorded in `run_config.json`, `normalization` and
  `normalization_settings`). Images of different channel sets in one run (roadmap G1; Spec `v05`,
  `v06`, `v17`) are normalized channel by channel ID: parameters are pooled and applied per ID, each
  patch keeps its image's own C order (`normalization_channels`), and no channel is padded or dropped.
  A folder or tree run checks
  every group of the planes it patches for a partial channel when the run is opened, from the
  table alone, and refuses it before any image is read or file written (issue #107). Nothing is
  fitted then: no finite pixels and zero spread are refused by the patching, only for a group a
  kept patch uses.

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

generate regions → filter → extract → **normalize** → apply mask → resize → export.

- Filters (`config.filters`) are evaluated on raw values.
- `extraction.mask_fill_value` is in normalized units; `NaN` is allowed.
- Resizing works on the float32 normalized values.

## 10. `patches.csv` columns

Optional columns appended after all existing columns in this order: `source_relative_path`,
four `normalization_*` columns, then `normalization_parameters_version`, `normalization_channels`
and one `Normalization_Offset_<ID>`/`Normalization_Scale_<ID>` pair per canonical channel ID, grouped
by channel in sorted ID order (normalization brick decisions N41, N42; CellPatcher follow-up C1;
channel IDs instead of C indices since normalization v0.5.0, Spec ADR 0003 HV2). Existing columns keep their names, order and values, so readers that select
columns by name are unaffected. With normalization off, the four `normalization_*` columns are
empty and there are no channel pairs.

| Column | Type | Meaning |
|---|---|---|
| `source_relative_path` | text | §2; filled whenever it is known, also without normalization |
| `normalization_method` | text | §6 name |
| `normalization_scope` | text | §7 scope value |
| `normalization_group` | text | §7 group key |
| `normalization_exact` | `true`/`false` | `true` when every channel's parameters are exact (§6) |
| `normalization_parameters_version` | `2` | The parameter columns' version (normalization v0.5.0); a row without it is refused on load |
| `normalization_channels` | text | The patch's channel IDs in its own C order, `;`-separated; each channel is normalized with its ID's pair. The same IDs are in the `channel_ids` column of every patch, with or without normalization (issue #125, configuration reference) |
| `Normalization_Offset_<ID>` | number | Offset of channel ID `<ID>` (a file run: the description's ID of each C index, `Fov.channel_ids`, which must equal the `plane_histograms.parquet` row's, else `channel_id_mismatch`; in memory, `image_metadata["channel_ids"]`, compared with the rows the same way. At a CSV scope an image of more than one channel without them is refused before any fit, `channel_ids_required` (v0.7.1; never matched by position), as is one plane of a multichannel image that its `image_metadata["c"]` does not name, without them or given the IDs of all its image's channels; at the patch scope, without IDs: `C<i>` by position, `R`/`G`/`B` for RGB) |
| `Normalization_Scale_<ID>` | number | Scale of channel ID `<ID>` |

The pairs are written by the normalization brick's `Parameters.to_columns()`, with full
precision (Python `repr` of the float). A table has one pair for every channel any of its
patches holds. A patch that keeps several channels fills every pair, and its `c` stays empty;
a split-channel patch (`c` = `i`), including one of a channel selection
(`split_channels=["<ID>", ...]`, follow-up C5, by channel ID only), fills only its own pair, from the group's
`Parameters.select([i])` (normalization brick N46), and leaves the others blank; a table whose
patches all come from one channel has only that channel's pair.
An RGB patch (§6) fills `C0`, `C1` and `C2` with the same shared offset and scale.

Tables written before 2026-10-28 had `;`-separated `normalization_offset` and
`normalization_scale` columns instead; since the compatibility sweep they are unknown columns,
refused by `read_patch_table`, and their runs' version-1 `run_config.json` is refused by every
reader. In memory, `PatchRegion.normalization_parameters` holds the brick's `Parameters`.

## 11. `run_config.json`

- The serialized config gains a `normalization` section (§13). Loading a `run_config.json`
  without it means normalization off.
- A top-level `normalization_inputs` object records: `plane_histograms_content_sha256` (since
  v0.10.0, the table's content digest, its identity: Spec ADR 0008 PQ6; before, `plane_histograms_sha256`,
  the file's SHA-256 as the manifest's `csv_sha256` recorded it), `schema_version` (`"6"` since v0.10.0), `manifest_used` and `manifest_version` (always `true` and the run's
  manifest version since v0.2.0, `"6"` since v0.10.0; `false`/`null`
  before, without a manifest) and
  `preprocessing_version`. Paths are not recorded, as they are machine-specific.
- With the `biological_repeat` scope, `normalization_inputs` also records
  `description_sha256`, the SHA-256 of the published description its repeat groups come from
  (before CP-1's trim: `experiment_design_file` and `experiment_design_sha256`).
- A top-level `normalization_settings` object holds the normalization brick's settings,
  every key: `NormalizationSettings.to_settings()["common"]` since v0.10.0 (normalization v0.10.0
  removed `to_dict`), the settings preprocessing's `ScalingFit.record()` holds too. Before v0.10.0 it
  was `to_dict()`: only the keys that apply, and `library_version`; such records stay readable.

## 12. Delivery

| Mode | How | Values |
|---|---|---|
| Normalized files (default) | `export.enabled=True`, `normalization.export_values="normalized"` | float32 `.tif`/`.npy` |
| Raw files plus parameters | `export.enabled=True`, `normalization.export_values="raw"` | Source dtype; the columns of §10 hold the parameters, and loaders normalize on load |
| In memory, eager | `common.extract_arrays=True` | float32 arrays in `PatchingResult.patch_arrays` |
| In memory, lazy | A NumPy iterator over patches (core: `iter_patch_arrays` for arrays, `iter_run_patch_arrays` for a folder or tree run, read through its preprocessing run) and `PatchTorchDataset` (torch extra, arrays) | float32, one patch at a time |

- All modes give identical arrays for the same configuration.
- Eager delivery estimates its memory first and stops above `normalization.memory_limit`,
  suggesting the lazy iterator.
- Loading raw files normalizes with the row's parameter columns (§10: the brick's
  `Parameters.from_columns`; the columns of tables written before normalization v0.5.0 are refused) and never
  recomputes parameters. The columns are read with the settings of the row's
  `run_config.json`, its scope included (`"fov"` when it names none, the default when such a record was written; `"image"` is read as `"fov"`): since normalization
  v0.3.3 (its #37) a row whose `normalization_scope` differs from that scope is refused; rows
  of a removed scope are read as §7 says.

## 13. Configuration

`config.normalization` (`NormalizationConfig`):

| Field | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | `bool` | `False` | Off keeps current behaviour exactly |
| `plane_histograms` | `str \| None` | `None` | Path of `plane_histograms.parquet` (§5) |
| `manifest` | `str \| None` | `None` | The run's `run_manifest.json`, next to the CSV; `None` uses it, and another file is refused (§5) |
| `experiment_root`, `masks_root` | `str \| None` | `None` | `run_patching` only: where the run's experiment and masks folder are now, if moved since the run; refused by folder and tree runs (since v0.2.0) |
| `method` | `str` | `"percentile"` | §6 |
| `percentile` | `tuple[float, float]` | `(1.0, 99.8)` | Low and high percentiles, `0 ≤ low < high ≤ 100` |
| `clip` | `tuple[float, float] \| None` | `None` | Limits applied right after normalizing (by CellPatcher, `np.clip` right after the brick's `Parameters.apply`), before masking and resizing; the same in eager, lazy, exported and raw-on-load delivery |
| `scope` | `str` | `"biological_repeat"` | §7: `"biological_repeat"`, `"fov"`, `"plane"` or `"patch"`, the scope words every brick shares (normalization v0.9.0, Spec ADR 0011); `"image"` is read as `"fov"` and never written. The default was `"image"` before v0.10.0 |
| `per_time_point` | `bool` | `False` | §7 |
| `patch_region` | `str \| None` | `None` | §8; `None` means `"mask"` in `cell` mode and `"patch"` otherwise |
| `export_values` | `str` | `"normalized"` | §12: `"normalized"` or `"raw"` |
| `memory_limit` | `int` | `4 * 1024**3` | Bytes, for eager delivery (§12) |
| `pooling` | `str` | `"pixels"` | §7: `"pixels"` or `"conditions"` |
| `image_type` | `str` | `"fluorescence"` | §6: `"fluorescence"` (each channel separately) or `"rgb"` (R, G and B together, `"percentile"` only, `extraction.split_channels=False`); must equal the image type the run's description declares (`Fov.image_type`, §5) |

`config.common` gained `mask_source` and `mask_label_name` (§4; removed in v0.2.0, CP-2b), and
`z_policy`/`t_policy`
(`"keep"` by default, or `"all"`, `"first"`, `"select"`; for Z, Z=1 passes and Z>1 is refused under every
value, `"max"`, `"mean"`, `"sum"` included, issue #83; T keeps all of them)
with `z_index`/`t_index` (`int | None`), which split T (and a one-plane Z) in folder, tree and
`run_patching` runs (§3; Milestone 2, decided October 2026).

## 14. Validation

Every message states what happened in plain language, lists the affected paths or patches,
and suggests an action, in the preprocessing brick's style. Technical details go to the log.

| Severity | Situations |
|---|---|
| Error (run blocked) | CSV missing for a CSV scope (biological_repeat, fov, plane); a preprocessing run `RunInputs` refuses, or a CSV, manifest or design other than the run's own (§5); any check of §5 failing; image without CSV rows at a CSV scope; a run without a published description (`A_DESCRIPTION_REQUIRED`), an image without a repeat group (`missing_repeat_group`) or with two (`repeat_group_conflict`) (§5); a removed scope (§7); an `image_type` other than the declared one (`Fov.image_type`), `"rgb"` with a method other than `"percentile"` or with `split_channels`, or `"rgb"` images that are not three 8- or 16-bit channels (§5, §6); merged channels or `repeat_to_rgb` under normalization (§3); plane over the memory limit; `"mask"`/`"bbox"` region outside `cell` mode; zero or non-finite scale, or no finite pixels, for a group; eager delivery over the memory limit; OME-Zarr input without `zarr` |
| Warning (run continues) | Patches discarded without spread or finite pixels (§8, D8); approximate parameters; group statistics include background pixels (once per run); the `biological_repeat` scope (one rescaling per biological repeat, shared by its conditions, reduces intensity differences between repeats but does not guarantee they vanish); a repeat group without images from some condition; the old scope word `image` (read as `fov`, `DeprecationWarning`) |

## 15. Deprecations

Deprecated when Milestone 3 was merged, each use emitting one `DeprecationWarning` naming the
replacement (`config.normalization`), and since removed (see each row); using a removed one is an error.

**No default rescaling or channel repetition (v0.2.0, CP-4, owner decision of 2026-11-02).**
`PatchTensorConfig.scale_policy` has **no default**: an omitted one is a `TypeError` naming
`"none"` (keep the values), the only choice since the compatibility sweep removed the deprecated
`"auto"`; `channel_policy` defaults to `"keep"`.
Requiring the choice, rather than defaulting to `"none"`, follows the science rules: code written
for the old default (`"auto"`) stops with an error instead of receiving values up to 65535 times
larger without a word, an implicit change of normalization either way; each caller's choice is
then explicit and stated in its code. A repetition (`"repeat_to_rgb"`) is done only when named and
recorded per dataset item (`channel_repeat`).

| Deprecated | Where |
|---|---|
| `normalize=`, `percentile=` arguments (**removed in v0.1.1**, D86) | `prepare_image_for_patching`, `iter_image_planes_for_patching`, `iter_cell_planes_for_patching` |
| `percentile_normalize`, `minmax_normalize` (**removed in v0.1.1**, D86) | `cellpatcher.preprocess` |
| `scale_policy="auto"` rescaling an integer patch by its dtype maximum (the default until v0.2.0rc1; **removed in the compatibility sweep**, refused with a `ValueError`) | `PatchTensorConfig` in `cellpatcher.torch_dataset` |
