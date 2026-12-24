# CellPatcher Configuration Reference

> See also: [Docs map](README.md) · [Quick start](quick_start.md) · [Patching modes](patching_modes.md) · [API examples](api_examples.md) · [Preprocessing](preprocessing.md) · [Config reference](configuration_reference.md)

This page lists every CellPatcher setting and every output file. It starts with the settings file
and how a run reads it, then has one section per settings table, in the order of the package's
`defaults.toml`: `common`, `filters`, `export`, `extraction`, `matching`, `normalization`, `cell`,
`grid`, `random`, `whole_fov`. The output files come last.

---

## Settings files

Every route takes the same three steps: load the settings, change what is needed, patch the
preprocessing run folder.

| Route | Load | Change | Patch |
|---|---|---|---|
| Python | `load_settings("cellpatcher.toml")` | `update_settings(settings, changes)` | `run_folder(run_folder, settings=settings)` |
| Command line | `cellpatcher settings -o cellpatcher.toml [--mode MODE]` writes every setting | edit the file, or `--set KEY=VALUE` | `cellpatcher run RUN --settings cellpatcher.toml` |
| Notebook | `default_settings()` | its widgets | its export, which is `run_folder` |
| In memory | `load_settings(...)` | `update_settings(...)` | `run_patching(images, masks, settings=settings, image_metadata=...)` |

`run_folder(run_folder, output=None, *, settings=None, experiment_root=None, masks_root=None,
check=False, progress=None)` takes the run folder that morphobricks-preprocessing wrote (by default
`<experiment>_MorphoBricks_Preprocessing`). `cellpatcher run`, `cellpatcher check` and the notebook
are the same call. See [Output folder](#output-folder) for what it writes.

### The file

A settings file is TOML (JSON when its name ends in `.json`): `settings_version = 1`, then one
table per section. `cellpatcher settings -o` writes every setting with its help as a comment, and
the settings that are off as commented lines (the off fields of the `common` sub-tables are named in
their help); `save_settings` writes the settings without comments. A file may also hold only what it
changes; everything else is the default.

| Section | Holds |
|---|---|
| `[common]` | What every mode uses: `mode`, `z_policy`, `z_index`, `t_policy`, `t_index`, `keep_border_objects` and the sub-tables `filters`, `export`, `extraction`, `matching`, `normalization` |
| `[entry]` | How a run picks the cell mode's objects: `mask_id`, `object_set`, `binary_mask_policy`. Used in cell mode only |
| `[cell]`, `[grid]`, `[random]`, `[whole_fov]` | What only that mode uses. Only the section of `common.mode` is used; the others are kept and checked |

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

With `--set`, a key is a dotted path and a value is one TOML value (text needs its quotes; a bare word is refused, and every bad item is named):
`--set 'common.mode="grid"' --set grid.tile_size=64 --set 'common.normalization.scope="fov"'`.

- The mode is `common.mode`. A top-level `mode` is refused.
- A setting with no default (`extraction.output_size`, `matching.mask_type`, `cell.max_area`,
  `entry.mask_id`, ...)
  is off. It is absent until set, and setting it to `None` turns it off again.
- An explicit `None` that is not a default (`random.seed = None`, unseeded) cannot be written in
  TOML: save that file as `.json`.
- The cell-only settings `apply_mask` and `mask_fill_value` are written in `[cell]`, and the choice
  of objects (`mask_id`, `object_set`, `binary_mask_policy`) in `[entry]`; under `[common]` they are
  refused, naming their section. They are used in cell mode only.

### Settings functions

`cellpatcher.settings` has `default_settings(mode=None)`, `load_settings(path_or_mapping=None,
mode=None)`, `update_settings(settings, changes)`, `save_settings(settings, path)`,
`request_parameters(settings, mode=None)`, `config_from_settings(settings, mode=None)` and
`settings_from_config(config)`. The first four are also exported from `cellpatcher`.
`request_parameters` gives `[common]` plus the mode's section as one flat mapping: exactly what one
run uses.

### Run facts that are not settings

These are facts of the run, or are set by the route. A settings file or `--set` holding one is
refused, naming why (`settings.NOT_SETTINGS`):

- `common.image_axes`, `common.mask_axes`: the run folder records each image's axes.
- `common.condition`, `common.biological_repeat`, `common.technical_repeat`: the run folder records
  each image's labels (in memory: `image_metadata`).
- `common.preprocessing_run`, `common.output_dir`: the arguments of `run_folder`.
- `common.extract_arrays`, `common.export.enabled`: a run folder always writes files;
  `run_patching(settings=...)` keeps the arrays in memory.
- `common.normalization.plane_histograms`, `manifest`, `experiment_root`, `masks_root`: the run
  folder's own.
- `cell.exclude_border`: write `common.keep_border_objects` (its inverse).

In memory, `run_patching(..., config=CellPatcherConfig(...))` is the alternative to `settings=`,
only for what settings cannot express: arrays whose axes are not `YX` (`common.image_axes`,
`mask_axes`, with Y before X) and export to `common.output_dir` from memory. Giving both is a
`TypeError`.

### Old files

`load_settings` also reads an old config JSON file and a `run_config.json`, both version 2
(`"run_config_version": 2`), as settings: what is not a setting is left out, `exclude_border`
becomes `common.keep_border_objects`, the choice of objects moves to `[entry]` and the other
cell-only fields to `[cell]`, and the scope word `image` is
read as `fov`. A settings file holding only one mode section and no `common.mode` takes that mode.
Settings files of v0.10.0 (TOML without `common.mode`, holding run facts) and v0.10.0 output
folders given as `--settings` are refused: write a new file with `cellpatcher settings -o FILE` and
copy the values over.

**Settings files of v0.11.0 and earlier** hold `keep_border_objects`, `mask_id`, `object_set` and
`binary_mask_policy` in `[cell]`. Such a file, mapping or `--set` is refused
(`ENTRY_SETTING_INVALID`), one line per key, naming the line to write:

| Was | Is now |
|---|---|
| `cell.keep_border_objects` | `common.keep_border_objects` |
| `cell.mask_id` | `entry.mask_id` |
| `cell.object_set` | `entry.object_set` |
| `cell.binary_mask_policy` | `entry.binary_mask_policy` |

The values and their meaning are unchanged. An earlier output folder given as `--settings` is still
read: its recorded settings are read under the new names.

---

## How a run reads the run folder

`run_folder` reads every image and mask through the preprocessing run, with the preprocessing
brick's `RunInputs`. CellPatcher finds, pairs and reads no file on its own.

- **Images.** The images the run recorded, sorted by path. Each image is read in its own layout,
  from the roles the run recorded for it: its T, Z and C axes in that order, then Y and X (`TYX`,
  `CYX`, `YX`, ...). A T or Z axis of length 1 is dropped under `"keep"` and kept (named `t0000`,
  `z000`) under the other plane policies. A 2-D image beside a stack has no Z or T. With a plane
  policy other than `"keep"`, only the chosen planes are read.
- **Labels.** Each image's `condition`, `biological_repeat`, `technical_repeat` and `position_id`
  are the ones the run recorded.
- **Masks.** The masks the run paired, read with the brick's label checks. `cell` mode always reads
  masks. `random` mode reads one as its sampling mask only when `matching.mask_type` is set or
  `random.min_mask_fraction` is above 0; masks the run recorded never restrict it on their own. `grid` and
  `whole_fov` read none. Each mask is read in its own layout
  (its T and Z axes, then Y and X).
- **Moved experiment.** `run_folder(..., experiment_root=, masks_root=)` (`--experiment-root`,
  `--masks-root`) say where the experiment and masks folders are now; left out, they are where the
  run recorded them. Every image and mask must still have the size and modification time the run
  recorded (copy with times kept, e.g. `cp -p`), or the run is refused (`RUN_FOLDER_STALE`, or
  `RUN_FOLDER_MOVED` when none is there).
- **Files added after the run.** An image or mask the run did not record is refused
  (`RUN_FOLDER_UNRECORDED`, naming the files). Run preprocessing again.
- **OME-Zarr.** A run with OME-Zarr images needs the `zarr` extra (`pip install
  "cellpatcher[zarr]"`).

The run is opened once per call; the next call checks every image and mask again.

### Finding images

The preprocessing run records only TIFF images (`.tif`, `.tiff`, optional `.ome`, any case) and
OME-Zarr images (`.zarr`, usually `.ome.zarr`), and CellPatcher patches only what the run recorded.
Convert other formats (PNG, JPEG, `.czi`, `.nd2`, ...) to TIFF or OME-Zarr before preprocessing.
Folder rules (layout, empty folders, links, system files) are the preprocessing brick's; see
[Folder layout](#folder-layout).

---

## `[common]`

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `mode` | `"cell"` | `cell`, `grid`, `random`, `whole_fov` | The patch mode |
| `z_policy` | `"keep"` | `keep`, `all`, `first`, `select` | Names the one Z plane of an image (Z=1); an image with Z>1 is refused |
| `z_index` | off | integer ≥ 0 | Z plane for `z_policy = "select"` |
| `t_policy` | `"keep"` | `keep`, `all`, `first`, `select` | How a T axis becomes 2-D planes |
| `t_index` | off | integer ≥ 0 | Time point for `t_policy = "select"` |
| `keep_border_objects` | `false` | `true`, `false` | Cell mode: keep objects that touch the image border |

**Plane policies.** `"keep"` keeps every plane in each patch. `"all"` makes one patch per plane
(`t` set, a `t<NNNN>` level in `patch_id`). `"first"` and `"select"` (with `z_index`/`t_index`)
take one plane. With both axes split, planes come in T-then-Z order (`.../t0001/z002/...`).

**Z stacks are refused.** An image or mask with more than one Z plane raises
`ZStackNotSupportedError`, under every `z_policy`. A single Z plane passes: `"keep"` keeps it, and
`"all"`, `"first"` or `"select"` name it (`z0`/`z1` set, a `z000` level in `patch_id`). To patch a
Z stack, project or select a plane with morphobricks-preprocessing (`convert --project`) first.

<a id="commonconfig"></a>**Masks with split planes.** A mask whose Z or T axis has the image's
length follows the image's planes (one label plane per image plane). A mask without that axis, or
with length 1, is shared by every plane. Any other length is an error. Every plane and channel patch
of an image shares one `position_id`.

**Reading planes.** With `"all"`, `"first"` or `"select"`, images are read one 2-D plane at a
time, so only the chosen planes are decoded. A plane that cannot be read whole within the
preprocessing brick's memory limit (1 GiB) stops the run. The patches are the same either way.

---

## `[common.filters]`

Filters run after the regions are generated, on raw values, in every mode. All are off by default.

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `min_foreground_fraction` | off | 0 to 1 | Least share of a patch's pixels above `foreground_threshold` |
| `foreground_threshold` | off | a number, `mean`, `median`, `otsu`, `percentile:<N>` | What counts as foreground (off: the image mean) |
| `min_mean_intensity` | off | a number | Least mean intensity of a patch |

The threshold words are computed over the whole array of the image patched (all its channels, and
every plane it keeps; with a plane policy other than `"keep"`, the one plane): `mean`,
`median`, `otsu` and `percentile:<N>` (the N-th percentile, e.g. `percentile:75`). `otsu` is the
preprocessing brick's, the one its image check reports: computed on the normalization brick's
histogram. For integer images up to 16 bits it equals the scikit-image Otsu (same threshold, same
foreground fraction); for floats (10,000 bins) and wider integers (65,536 bins) it is the midpoint of
a bin and can differ slightly. NaN and inf pixels are ignored for the threshold; `bool` and `float16`
images are cast losslessly (to `uint8`, `float32`) first. Foreground is the pixels above the threshold.

---

## `[common.export]`

A run folder is always exported. `run_patching(settings=...)` exports nothing.

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `save_metadata_csv` | `true` | `true`, `false` | Write `patches.csv`, `images.csv` and `positions.csv` |
| `image_format` | `"tif"` | `tif`, `tiff`, `npy` | Patch file format (`tif` and `tiff` both write TIFF) |
| `save_run_config` | `true` | `true`, `false` | Write `run_config.json`, named in each row's `config_file` |

**TIFF patches.** Each TIFF patch is written with an explicit photometric, never guessed from the
array's shape:

- **Planes** (`minisblack`, one page per Y/X plane, so a `CYX` patch has one page per channel) for
  every patch, except
- **RGB** for a patch holding the three channels of an `rgb` image, as the run's description
  declares it (in memory: `image_metadata["image_type"] = "rgb"`, or
  `normalization.image_type = "rgb"`). Its C axis must come just before Y and X (`CYX`) or last
  (`YXC`); any other `rgb` patch is refused before any file is written. A single split channel of
  an `rgb` image is a plane.

`image_metadata["image_type"]` takes the description's values, `"channels"` or `"rgb"`. The patch's
channel IDs are written in the TIFF's JSON image description as `"channel_ids"`
(`tifffile.TiffFile(path).shaped_metadata[0]["channel_ids"]`); `patches.csv` stays the reference. A
`.npy` patch holds the pixels only. `read_array`, `iter_exported_patches` and
`ExportedPatchTorchDataset` read the same pixels, shape and dtype from either format.
`cellpatcher.io.write_array` follows the same rule: planes unless `photometric="rgb"`, laid out
from the `axes` it is given (required for a TIFF).

---

## `[common.extraction]`

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `pad_mode` | `"clip"` | `clip`, `constant` | Cell patch past the image edge: keep the part inside the image (a smaller patch), or pad with `constant_values` to the full `patch_size` |
| `constant_values` | `0.0` | a number the image type can hold | Fill value of `pad_mode = "constant"`. Refused, naming setting, value and type, before any patch is made, when the image type cannot hold it (on `uint16`: `-1`, `70000`, `0.5` and NaN). A float image takes NaN, and rounds the value to its precision like its own pixels (on `float32`, `0.1` is written as 0.10000000149) |
| `output_size` | off | a side in px, or `[height, width]` | Resize every patch to this size |
| `resize_order` | `1` | integer ≥ 0 | Spline order of resizing (0 nearest, 1 bilinear, 3 bicubic) |
| `split_channels` | `false` | `true`, `false`, a list of channel IDs | One patch per channel |

With `pad_mode = "constant"`, `y0`, `y1`, `x0` and `x1` in `patches.csv` still give the part of a cell
patch inside the image; the `requested_*` columns give the full square and the `pad_*` columns what was
added. The intensity and foreground filters judge the pixels inside the image only, so padding never
changes which patches are kept. A partial grid tile (`grid.include_partial`) is never padded.

Resizing uses `scipy.ndimage.zoom` (a core dependency) for every `resize_order`.

**`split_channels`.** `true` makes each region one single-channel patch per channel of its image.
A list of channel IDs (for example `["DNA"]` or `["DNA", "ACTIN"]`) makes one patch per named
channel only, in each image's C order. Channels are chosen by ID only, never by position: `[1]` is
not a valid value. In a run folder the IDs are those of the run's description; an ID that some
image lacks is refused before anything is read (`A_SCOPE_INCOMPLETE`, "present in k of n images").
In memory each image needs `image_metadata[i]["channel_ids"]`, one ID per C index. A split patch
keeps the region's coordinates and `position_id`, gets `c` (its C index in its image, a `c<index>`
level in `patch_id`) and `channel_id` (its channel's ID). Filters, masking and resizing are applied
before splitting.

`cell.apply_mask` and `cell.mask_fill_value` are extraction steps of cell mode; see
[`[cell]`](#cell).

---

## `[common.matching]`

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `mask_type` | off | a mask type the run recorded | Which masks to use (off: in `cell` mode the run's only type; in `random` mode no mask, the whole image is sampled) |

The preprocessing run pairs images and masks; CellPatcher uses the pairing it recorded. A run with
several mask types needs `mask_type` (or `entry.mask_id`) in `cell` mode, and in `random` mode when
`random.min_mask_fraction` is above 0; no other mode reads masks. A mask is a TIFF file in the masks folder, in either layout
(they may be mixed), or a label image of an OME-Zarr image (its type is its name):

| Layout | Example for image `ctrl/rep1/img_01.tif` |
|---|---|
| `<mask type>/<image's folders>/<image name>.tif` | `masks/cells/ctrl/rep1/img_01.tif` |
| `<image's folders>/<image name>_<mask type>.tif` | `masks/ctrl/rep1/img_01_cells.tif` |

The image's folders are its path below the experiment folder; the image name is its `position_id`.
Names are compared ignoring case. The masks folder may not be inside the experiment folder. The
preprocessing run refuses an ambiguous mask, a mask with unusable axes or non-integer pixels, and two
masks of one type for one image. CellPatcher refuses an image without a mask of the type when it
reads masks. The cell mode's mask ID is [`entry.mask_id`](#entry).

---

## `[common.normalization]`

Normalization with the preprocessing run's statistics, following the
[normalization contract](normalization_contract.md); user guide: [Normalization](normalization.md).
Off by default: then patch arrays are unchanged and the `normalization_*` columns stay empty.

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `enabled` | `false` | `true`, `false` | Normalize every patch |
| `method` | `"percentile"` | `minmax`, `percentile`, `zscore`, `robust_zscore` | How offset and scale are computed (`robust_zscore`: MAD × 1.4826) |
| `percentile` | `[1.0, 99.8]` | `0 ≤ low < high ≤ 100` | Low and high percentile of `percentile` |
| `clip` | off | `[low, high]` | Clip values right after normalizing, e.g. `[0, 1]` |
| `scope` | `"biological_repeat"` | `biological_repeat`, `fov`, `plane`, `patch` | Which pixels the parameters come from |
| `per_time_point` | `false` | `true`, `false` | Normalize each time point separately |
| `patch_region` | off | `mask`, `bbox`, `patch` | Pixels of `scope = "patch"` (off: `mask` in cell mode, else `patch`) |
| `export_values` | `"normalized"` | `normalized`, `raw` | What exported files hold |
| `memory_limit` | `4294967296` | bytes | Limit for normalized arrays kept in memory |
| `pooling` | `"pixels"` | `pixels`, `conditions` | Weighting within a biological-repeat group |
| `image_type` | `"fluorescence"` | `fluorescence`, `rgb` | Per channel, or one offset and scale for R, G and B |
| `partial_channels` | `"refuse"` | `refuse`, `planes_with_channel` | A channel only some planes of a group have |

**`scope`.**
- `biological_repeat`: one repeat group, the same biological repeat in every condition with its
  technical repeats merged, as the run's description pairs them (`Fov.repeat_group`). An image
  without one is refused (`missing_repeat_group`).
- `fov`: all Z and T planes of the source image. The old word `image` is read as `fov` with a
  `DeprecationWarning`.
- `plane`: one Z and T plane of the source image.
- `patch`: the patch's own pixels (`patch_region`: `mask` the patch's own label, `bbox` the label's
  whole bounding box, `patch` every pixel). Padding is never used.

Parameters are per channel, except for `image_type = "rgb"`. `condition` and `technical_repeat`
are not scopes.

**`pooling`** (biological-repeat scope only): `pixels` counts each pixel once; `conditions` weighs
each condition of a repeat group the same.

**`image_type`.** `rgb` is for colour images of three 8- or 16-bit channels, normalized with
StarDist's percentile method: one offset and scale from the R, G and B pixels together, written for
each of the three channel IDs. It needs `method = "percentile"` and `split_channels = false`. In a
run folder it must equal the image type the run's description declares for every image (`rgb`, or
`channels` for `fluorescence`); a contradicting setting is refused, naming both
(`image_type_differs`).

**`partial_channels`.** Images with different channel sets are normalized in one run, matched by
channel ID; nothing is padded or dropped, and each patch keeps its image's C order. A channel that
only some planes of a fitted group have is refused (`A_SCOPE_INCOMPLETE`) unless
`planes_with_channel`, which pools it over the planes that have it (recorded in `run_config.json`).

**`export_values = "raw"`** writes the source values (float32 when resized or masked), with the
parameters in `patches.csv`, to be normalized on load.

**What happens.**
- The steps are: generate, filter, extract, **normalize**, clip, apply mask, resize, export.
  Filters see raw values; `cell.mask_fill_value` is in normalized units (`NaN` allowed); resizing
  works on float32 values. Padding from `pad_mode = "constant"` is normalized like the raw value
  `constant_values`.
- Each patch becomes `(pixels - offset) / scale` per channel, float32.
- The `biological_repeat`, `fov` and `plane` scopes pool the rows of `plane_histograms.parquet` of
  the patch's group (per channel, and per `t` with `per_time_point`), including planes that were not
  patched.
- Before anything is normalized, every patched plane must have its histogram row with the same
  labels, dtype, size, extrema and finite pixel count, and each image must match the run's manifest.
- Normalization needs one plane per patch: `t_policy = "keep"` along a T axis longer than 1 stops
  the run.
- A group with no finite pixels or zero spread stops the run, listing the groups. At the `patch`
  scope, a patch whose own pixels have zero spread or no finite pixels is discarded (not exported or
  delivered), and one `NormalizationWarning` lists them.
- Warnings (`cellpatcher.normalization.NormalizationWarning`) say when parameters are approximate
  (float images), when group statistics include background, that the `biological_repeat` scope
  applies one rescaling per biological repeat, shared by its conditions, which reduces intensity
  differences between repeats but does not guarantee they vanish, and when a repeat group
  lacks some condition.

**Delivery.** Every mode gives the same arrays for the same settings (raw files of resized or
masked patches up to float32 rounding):

| Mode | How | Values |
|---|---|---|
| Normalized files (default) | `run_folder` | float32 `.tif`/`.npy` |
| Raw files plus parameters | `export_values = "raw"`; read with `cellpatcher.iter_exported_patches(csv)` or `ExportedPatchTorchDataset` | normalized on load from each row's `Normalization_Offset_<ID>`/`Normalization_Scale_<ID>` |
| In memory, all at once | `run_patching(..., settings=...)`, arrays in `result.patch_arrays` | float32, within `memory_limit` |
| In memory, one at a time | `iter_run_patch_arrays(patches, config)` for a run folder's patches; `iter_patch_arrays(patches, images, config, masks=...)` for arrays | float32 |

```python
from cellpatcher import iter_run_patch_arrays, load_settings, read_patch_table, run_folder
from cellpatcher.run_config_file import config_from_dict

result = run_folder("experiment_MorphoBricks_Preprocessing", settings=load_settings("cellpatcher.toml"))
patches, run_config = read_patch_table(result.output / "patches.csv")
for patch, array in iter_run_patch_arrays(patches, config_from_dict(run_config)):  # experiment_root=, masks_root= if moved
    ...  # one patch at a time, read again through the run
```

The exported-patch readers check each row's `config_file` before delivering any patch: the
`run_config.json` must be named by every row or by none, be one file, exist, and be version 2. Rows
with `Normalization_` columns and no `config_file` are refused too. Each refusal is a
`PatchTableError` (a `ValueError`).

**In memory.** `run_patching` normalizes too. For the `biological_repeat`, `fov` and `plane`
scopes, each image needs `image_metadata=[{"source_relative_path": ...}]` and its labels, and the
config needs `normalization.plane_histograms`. `normalization.experiment_root`/`masks_root` say
where a moved experiment is, for `run_patching` at these scopes only.

---

## `[entry]`

How a run picks the cell mode's objects (Spec ADR 0013: one `[entry]` section in every brick). Used
in cell mode only; the other modes keep it unused.

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `mask_id` | off | a mask ID of the run's description | The mask whose objects are patched |
| `object_set` | off | letters, digits, `.`, `_`, `-` | Name of the object set (`object_set` column, `patch_id` level) |
| `binary_mask_policy` | off | `connected_components` | Turn a mask the run describes as `binary` into objects |

**Masks.** An `instances` mask is used as given; each non-zero integer is one object. A mask the
run's description declares `binary` is refused (`A_MASK_NOT_INSTANCES`) unless
`entry.binary_mask_policy = "connected_components"`: then preprocessing labels it (8-connected), a
`UserWarning` says so, and `run_config.json` records the conversion under `mask_conversions`. A
`parent_labels` (grouped) mask is never an object set. In memory a mask must be a plain integer
NumPy array, used as stored, and `binary_mask_policy` is refused. Labels above the int32 maximum, or
negative, raise `cellpatcher.LabelRangeError`.

**`mask_id`.** Off: the description's one mask whose source type is `matching.mask_type` (or the
run's only type). Given with `mask_type`, both must name the same mask. An undeclared ID, or a mask
some image lacks, is refused before any read (`A_SCOPE_INCOMPLETE`).

**`object_set`.** Off: the mask ID the run bound (in memory: `"mask"`). `image_metadata[i]["object_set"]`
wins over the setting.

---

## `[cell]`

Patches centred on each object of an instance mask. A mask is required.

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `patch_size` | `"auto"` | a side in px, or `auto` | Side of the square patch around each object |
| `center_on` | `"bbox_center"` | `bbox_center`, `centroid` | Where each patch is centred |
| `min_area` | `1` | integer ≥ 1 | Smallest object area kept (px²) |
| `max_area` | off | integer ≥ `min_area` | Largest object area kept (px²) |
| `apply_mask` | `false` | `true`, `false` | Blank the pixels outside each patch's object |
| `mask_fill_value` | `0.0` | a number | Value of the pixels `apply_mask` blanks |

**`patch_size = "auto"`.** On a run folder, `auto` is one side for every object: the largest side
of the objects the run keeps (by `common.keep_border_objects` and the area settings), over every
FOV. It is recorded as `cell.patch_size_fitted` in `morphobricks_entry.json` and as
`patch_size_fit` in `run_config.json`. In memory (`run_patching`), `auto` sizes each patch to its own object.
`scan_cell_patch_size()` suggests a fixed size.

**`apply_mask`** sets the pixels outside the patch's own label to `mask_fill_value`, before resizing
and export.

---

## `[grid]`

Regular square tiles over the whole image.

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `tile_size` | `128` | integer > 0 | Side of each square tile (px) |
| `overlap` | `0.0` | `0 ≤ overlap < 1` | Fraction of a tile shared with its neighbour (`0.1` = 10%) |
| `include_partial` | `false` | `true`, `false` | Also cover the far edges that whole tiles leave out |
| `partial_mode` | `"flush"` | `flush`, `clipped` | How `include_partial` covers the far edge |

`flush` adds the tiles clipped by the far edge and, when the stride does not end there, one full
tile flush with the edge (it overlaps its neighbours). `clipped` adds only the clipped edge tiles
(each records its full `requested_y1`/`requested_x1`); with `overlap = 0` every pixel is in exactly
one tile. `clipped` needs `include_partial = true`.

---

## `[random]`

Randomly placed square patches of a fixed size.

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `patch_size` | `128` | integer > 0 | Side of each square patch (px) |
| `n_patches` | `100` | integer > 0 | Patches drawn per image (plane) |
| `seed` | `0` | integer ≥ 0, or `None` | Seed combined with each plane's identity (`None`: unseeded) |
| `seed_scope` | `"plane_channel"` | `plane_channel`, `plane`, `position` | Identity each seed is derived from |
| `min_mask_fraction` | off | 0 to 1 | Least share of a draw's pixels inside the sampling mask |

**Seeds.** Each image, or each plane with split planes, is sampled with a seed from `seed` and its
identity, never its place in the run (see [Random seeds](#random-seeds)). `seed_scope`:
`plane_channel` uses `position_id`, `t`, `z` and `c`; `plane` drops `c` (every channel given as its
own image gets the same rectangles); `position` uses `position_id` only (every plane of a position
gets the same rectangles). Channels split with `split_channels` always share their region's
rectangles.

**Sampling mask.** In a file run, `common.matching.mask_type` names it; `min_mask_fraction` above 0
alone asks for the run's only mask type (with several, the run is refused until you name one). With neither,
patches are drawn from the whole image, also when the run recorded masks. One stream of draws comes from the seed, `y0` then `x0` per draw, whatever the
mask. With `min_mask_fraction` off, a draw needs at least one mask pixel. With `0`, a non-empty mask
excludes nothing (the rectangles are those of a run without it; a `UserWarning` says so). Above 0,
the patches are the draws that reach the fraction, in order. When a non-empty mask cannot give
`n_patches` draws within `max(1000, 50 × n_patches)` attempts, the image is refused with
`SamplingExhaustedError`. An empty mask gives no patch (reason `empty_region` in `images.csv`), and
the run goes on.

---

## `[whole_fov]`

One patch per image (plane): the whole field of view.

| Setting | Default | Allowed values | Description |
|---|---|---|---|
| `square_cover` | `false` | `true`, `false` | Also add the squares of the short side that cover each FOV |

With `square_cover`, each whole-FOV region is followed by the ⌈long ÷ short⌉ squares of the short
side that cover it, evenly spaced: mode `whole_fov_square`, `patch_id` `<parent>/sq<N>`, with
`parent_id` and `square_index` set.

---

## Output folder

`run_folder` writes to `output`, by default `<run folder>__cellpatcher`:

| File | Content |
|---|---|
| `patches.csv` | One row per patch ([columns](#patchescsv)) |
| `images.csv` | One row per input image ([columns](#imagescsv)) |
| `positions.csv` | One row per position ([columns](#positionscsv)) |
| `run_config.json` | The full config of the run ([keys](#run_configjson)) |
| `settings_used.toml` | The settings of the run, a settings file: run it again with `--settings` |
| `morphobricks_entry.json` | The run's record: run folder, settings, code identity, output hashes |
| `<condition>/<biological_repeat>[/<technical_repeat>]/` | The patch files |

Running again with the same settings into the same folder reuses the output; any other existing
folder is refused, never written into. An editable install (`pip install -e .`) cannot prove its
code identity, so a rerun is refused (`ENTRY_IDENTITY_UNCERTAIN`): give a new `--output`.
`run_folder(..., check=True)` (`cellpatcher check`) runs every check and writes nothing.
`run_folder(..., progress=...)` calls `progress(completed, total, leaf)` before each output folder and
once at the end (`leaf=None`).

### Folder layout

The experiment layout is `experiment/condition/biological_repeat/technical_repeat/images`. Levels
may be left out from the bottom up only; a missing level is the label `"single"`
(`cellpatcher.SINGLE_CONDITION_LABEL`, `SINGLE_BIOLOGICAL_REPEAT_LABEL`,
`SINGLE_TECHNICAL_REPEAT_LABEL`). The preprocessing run applies these rules; CellPatcher takes its
labels.

| Experiment | Labels | Patch files in |
|---|---|---|
| `<condition>/<biological_repeat>/<images>` | as named, technical repeat `single` | `<condition>/<biological_repeat>/` |
| `<condition>/<biological_repeat>/<technical_repeat>/<images>` | as named | `<condition>/<biological_repeat>/<technical_repeat>/` |
| `<condition>/<images>` | biological repeat `single` | `<condition>/single/` |
| `<images>` in the root | condition and biological repeat `single` | `single/single/` |

- A technical-repeat level needs the biological-repeat level above it: in `<condition>/<well>/<images>`
  the wells are read as biological repeats.
- A folder mixing image files with subfolders is refused (`tiff_outside_leaf`), as are a fourth
  level, folder names differing only in case, a `Single` folder, a `single` folder beside other
  folders, and two images of one folder with the same name apart from the extension.
- A folder with no images and no subfolders is left out with a `UserWarning`.
- System files and folders are ignored: names starting with `.`, `Thumbs.db`, `desktop.ini`,
  `__MACOSX`.
- Image files and folders may be symbolic links that stay inside the experiment folder; `image_file`
  and `source_relative_path` are the link's. A link out of the folder, a file reached twice, a loop
  or a mounted folder is refused.
- The masks folder mirrors the experiment in the layouts of [`[common.matching]`](#commonmatching).

There is one `patches.csv`, `images.csv`, `positions.csv` and `run_config.json`, directly in the
output folder; each row's `patch_file` is the path relative to `patches.csv`.

### `patches.csv`

One row per patch (a `PatchRegion`). The columns come in this order; a reader should select them by
name. Columns that do not apply are empty, never left out.

Names such as `01` are text in every CSV file here. Excel and a plain `pandas.read_csv` turn them into 1: read these
columns as text, e.g. `dtype={"condition": str, "biological_repeat": str, "technical_repeat": str, "position_id": str}`.

| Column | Description |
|---|---|
| `patch_id` | The patch's identifier, from its FOV and coordinates ([Patch identity](#patch-identity)) |
| `image_id` | The image's place in the run (`image_0000`, ...), restarting in every `<condition>/<biological_repeat>[/<technical_repeat>]` folder of patch files; joins `images.csv` |
| `mode` | `cell`, `grid`, `random`, `whole_fov` or `whole_fov_square` |
| `condition`, `biological_repeat`, `technical_repeat` | The image's labels (`single` for a missing level) |
| `position_id` | The XY acquisition position; shared by every plane and channel of one position |
| `image_file`, `mask_file` | The source image and mask file names (empty without a mask) |
| `y0`, `y1`, `x0`, `x1` | The rectangle in the image, half-open (`y0` included, `y1` not) |
| `height`, `width` | `y1 - y0`, `x1 - x0` |
| `z0`, `z1` | The Z plane, half-open, one plane thick; empty without a Z plane |
| `t`, `c` | The time point and channel index; empty when the patch keeps every one |
| `label_id` | The object's label (cell mode) |
| `center_y`, `center_x` | The patch centre in pixels; in cell mode the object's centre (`center_on`), on which the patch is centred before clipping |
| `center_z` | Reserved; empty |
| `touches_border` | Whether the patch's rectangle touches the image border; in cell mode, whether the object's own pixels do (as `object_touches_image_border`) |
| `area_px` | The object's area in pixels (cell mode) |
| `patch_file` | The exported file, relative to `patches.csv` |
| `output_height`, `output_width` | The exported array's Y/X size (differs from `height`/`width` when resized) |
| `config_file` | The `run_config.json` of the run |
| `valid`, `reason` | Reserved; always `True` and empty |
| `source_relative_path` | The image's path under the experiment folder, `/`-separated; links the patch to the preprocessing run's planes |
| `normalization_method` | e.g. `percentile 1-99.8`; empty without normalization |
| `normalization_scope` | The scope used |
| `normalization_group` | The group the parameters come from: the repeat group (`biological_repeat` scope), `<source_relative_path>` (`fov`), the plane's `plane_id` (`plane`), or `<source_relative_path>::<patch_id>` (`patch`); `::t=<t>` added with `per_time_point` |
| `normalization_exact` | `true` when the parameters are exact, `false` when approximated from histograms |
| `normalization_parameters_version` | `2` |
| `normalization_channels` | The patch's channel IDs in its C order, `;`-separated |
| `Normalization_Offset_<ID>`, `Normalization_Scale_<ID>` | One pair per channel ID, in sorted ID order; a split-channel patch fills only its channel's pair |
| `image_height`, `image_width` | The source image's (plane's) Y/X size |
| `pad_top`, `pad_bottom`, `pad_left`, `pad_right` | Rows/columns of `constant_values` added on each side, before resizing; `0` when not padded |
| `resized` | Whether `output_size` changed the patch's Y/X shape |
| `output_axes` | The exported array's axes, e.g. `CYX`, `YX` (the files carry none) |
| `object_set` | The object set of `label_id` (cell mode) |
| `requested_y0`, `requested_y1`, `requested_x0`, `requested_x1` | The rectangle intended before clipping to the image; equal to `y0`... when not clipped |
| `patch_touches_image_border` | Whether the rectangle meets an image edge |
| `object_touches_image_border` | Whether the object's own pixels meet an image edge (cell mode) |
| `parent_id`, `square_index` | For `whole_fov_square`: the whole-FOV patch it covers, and its place along the long side |
| `channel_id` | The channel ID of `c`; empty when the patch holds every channel |
| `channel_ids` | The ID of every channel plane the patch holds, in its C order, `;`-separated (`DNA;ACTIN`) |
| `mask_fraction_<name>` | The share of the rectangle inside each named mask: `own_object` (cell mode: inside the object's own label) and each mask given to `run_patching(..., fraction_masks=...)` |

`output_height`, `output_width`, the `pad_*` columns, `resized` and `output_axes` are empty when no
arrays were extracted. Match array planes to channels by `channel_ids`, never by position.
`cellpatcher.read_patch_table(csv)` reads the table back as `PatchRegion` objects with its
`run_config.json`.

**Shared MorphoBricks columns.** `condition`, `biological_repeat`, `technical_repeat`,
`position_id`, `image_file`, `mask_file`, `patch_file` and the 0-based plane indices `z0`/`z1`,
`t`, `c` are the columns shared by every MorphoBricks brick. The FOV key is `condition` +
`biological_repeat` + `technical_repeat` + `position_id`. In memory, `run_patching` takes the labels,
`position_id`, `image_file` and `mask_file` from `image_metadata`; a label not given is `"single"`,
so these columns are never empty.

**`biological_repeat`** was called `repeat`. `repeat` is refused everywhere: as a keyword, a settings
key, a `run_config.json` key, and as a `patches.csv` column (`read_patch_table` and
`ExportedPatchTorchDataset` refuse such a table).

### Patch identity

A patch's identity comes only from its FOV and its own coordinates, never from the place of its
image in the run: the same file gives the same `patch_id` alone or among others, and a rerun writes
the same `patches.csv`. The code is `cellpatcher.ids`.

**`position_id`** is always filled. A value given in `image_metadata=[{"position_id": ...}]` wins,
kept verbatim. Otherwise one file is one position, named by the image name without its extension
(`img.ome.tif` and `img.ome.zarr` give `img`). It is unique within its technical repeat, ignoring
case. Labels and `position_id` must be text without surrounding whitespace and not a name tables
read as missing (`""`, `NA`, `nan`, `none`, `null`, `n/a`, `<NA>`, any case); names of one level that
differ only in case are refused. Plane indices in `image_metadata` must be integers ≥ 0. An
in-memory image with neither `position_id` nor `image_file` is refused. A file holding several
images or series (an OME-Zarr plate, a multi-series TIFF) is refused.

**`object_set`** (cell mode; empty otherwise): `image_metadata[i]["object_set"]`, else
`entry.object_set`, else the mask ID the run's description bound, else (in memory only) `"mask"`.

**`patch_id` grammar.** Levels are joined by `/`; absent levels are left out:

```text
patch_id := condition "/" biological_repeat "/" technical_repeat "/" position_id "/"
            [object_set "/"] ["t" T "/"] ["z" Z "/"] ["c" C "/"] token
token    := "label" LABEL                                (cell)
          | "grid-y" Y0 "-x" X0 "-h" H "-w" W            (grid)
          | "random-y" Y0 "-x" X0 "-h" H "-w" W ["-n" K] (random)
          | "whole_fov"                                  (whole_fov)
          | "whole_fov/sq" N                             (whole_fov_square)
```

`T` is `t` with 4 digits, `Z` is `z0` with 3 digits, `C` is `c` unpadded; each is present when the
patch has that index. `LABEL` is the object's `label_id`; `Y0`/`X0`/`H`/`W` are the rectangle's
top-left corner and size. `K` (2, 3, ...) numbers repeated draws of the same rectangle in one random
plane. A `patch_id` is never parsed: every level is its own column.

| Run | `patch_id` | Exported file |
|---|---|---|
| Cell mode, `ctrl/2026_01_01/B02/img.tif`, mask ID `cells` | `ctrl/2026_01_01/B02/img/cells/label42` | `ctrl/2026_01_01/B02/ctrl_2026_01_01_B02_img_cells_label42.tif` |
| Grid mode, `img.tif` in the root | `single/single/single/img/grid-y0-x128-h128-w128` | `single/single/single_single_single_img_grid-y0-x128-h128-w128.tif` |
| Cell mode, `t_policy = "all"`, `split_channels = true`, mask ID `nuclei` | `ctrl/2026_01_01/B02/fov1/nuclei/t0003/c1/label7` | `ctrl/2026_01_01/B02/ctrl_2026_01_01_B02_fov1_nuclei_t0003_c1_label7.tif` |

A file name is `sanitize_filename(patch_id)` plus the extension: `/` and every character other than
letters, digits, `.`, `_` and `-` become `_`. Two ids giving the same file name are refused, and so
are two patches with the same `patch_id` (other than repeated random draws).

<a id="random-seeds"></a>**Random seeds.** Each image, or each plane with split planes, is sampled
with `numpy.random.SeedSequence([random.seed, *w])`, where `w` are the eight 32-bit little-endian
words of the SHA-256 of the compact UTF-8 JSON array
`["<condition>","<biological_repeat>","<technical_repeat>","<position_id>","t=<t>","z=<z>","c=<c>"]`
(`json.dumps(parts, ensure_ascii=False, separators=(",", ":"))`; the indices kept by `seed_scope`,
`-` for an absent index). One 64-bit state word of it seeds the generator
(`cellpatcher.ids.random_seed`). Another `seed`, position or plane gives other rectangles.

### `images.csv`

Beside every `patches.csv`, one row per input image the run considered, including images that gave
no patch. In memory: `PatchingResult.image_records`.

| Column | Description |
|---|---|
| `condition`, `biological_repeat`, `technical_repeat` | As in `patches.csv` |
| `image_id` | As in `patches.csv` |
| `image_file`, `mask_file`, `source_relative_path` | As in `patches.csv`; empty when not known |
| `image_height`, `image_width` | The image's Y/X size; empty for a skipped image |
| `n_patches` | The image's rows in `patches.csv` (one per channel patch with `split_channels`) |
| `status` | `processed` (`n_patches` > 0), `no_patches` (patched, none kept) or `skipped` (nothing to patch) |
| `reason` | Empty for `processed`; otherwise the step that left no patch (below) |
| `position_id` | The `position_id` of its patches, also for an image without patches |
| `n_regions`, `n_kept`, `n_normalized` | Regions the patch mode generated, those left after the filters, and after normalization (counted before `split_channels`; `0` when skipped) |

`reason` for `no_patches` is one of: `the patch mode generated no region in this image` (e.g. no
object, or every object excluded by border or area), `empty_region` (random mode: every sampling
mask of the image is empty), `the filters removed all <n> region(s)`, or `normalization discarded
all <n> patch(es): they cannot be normalized from their own pixels`. For `skipped`: `the image has
no plane to patch along the axes split by z_policy/t_policy`.

There is no `failed` status: an image that cannot be read, matched or patched stops the run before
any table is written. Each `patches.csv` row joins exactly one `images.csv` row on `condition`,
`biological_repeat`, `technical_repeat`, `image_id` and `image_file`, with the same `position_id`.

### `positions.csv`

Beside `images.csv`, one row per position (FOV), grouping its source images, planes and channels.
In memory: `cellpatcher.types.position_records(image_records)`.

| Column | Description |
|---|---|
| `condition`, `biological_repeat`, `technical_repeat`, `position_id` | The FOV key, as in `patches.csv` |
| `repeat_group`, `condition_id`, `technical_repeat_id` | The IDs of the run's description; empty only in memory when not given |
| `n_source_images` | The number of its `images.csv` rows |
| `source_relative_paths`, `image_files`, `mask_files` | JSON arrays of the source images' values (provenance, not the key) |
| `status` | `analysed`, `analysed_no_regions`, `all_regions_filtered`, `all_rejected_by_normalization`, `skipped` or `partly_skipped` |
| `reason` | Empty for `analysed`; otherwise the step that left no patch, and which images were skipped |
| `n_regions`, `n_kept`, `n_normalized`, `n_patches` | The sums over its source images |
| `schema_version` | `1` |

Statuses: `analysed` has at least one patch; `analysed_no_regions` had no region from the patch mode
(e.g. no object, or `empty_region`); `all_regions_filtered` lost every region to the filters;
`all_rejected_by_normalization` lost every patch to normalization; `skipped` had nothing to patch in
any source image; `partly_skipped` had some source images skipped. A failing image stops the run, so
failed or never-discovered acquisitions are not rows: a position missing from `positions.csv` was not
observed. Columns added later go after `schema_version`, which changes only when a column is renamed,
removed or reinterpreted.

**For MorphoCoverage, give `positions.csv` as the FOV table.**
It carries the canonical IDs of the run's description beside the FOV key, so MorphoCoverage pairs the
biological repeats by `repeat_group` and names the conditions by `condition_id`. `patches.csv` and
`images.csv` do not carry them, and `patches.csv` given alone is refused (`repeat_group_absent`). Give
`patches.csv` (or a feature table keyed by its rows) as the observation table and `positions.csv` as its
FOV table: in MorphoCoverage's settings `[table] fovs = "<output folder>/positions.csv"`, or `fovs=` in
Python. Every acquired position is a row, so MorphoCoverage also counts the positions that gave no patch.

MorphoCoverage refuses the column `image_files` of `positions.csv` as a misspelling of `image_file`
(checked end to end on 9 December 2026 with MorphoCoverage 0.3.0, `d9e596c`). Until that is settled,
give it a copy without that column; the copy then runs through `run_folder` and its report:

```python
import pandas as pd

positions = pd.read_csv("positions.csv", dtype=str, keep_default_na=False)
positions.drop(columns=["image_files"]).to_csv("positions_for_morphocoverage.csv", index=False)
```

### `run_config.json`

The full config of the run, named by every row's `config_file`. With a `patches.csv` row it is
enough to reproduce the patch.

| Key | Content |
|---|---|
| `run_config_version` | `2`; readers refuse any other version, and a file without one |
| `code` | `cellpatcher`: the CellPatcher that wrote the run, as preprocessing records code: `distribution`, `version`, `verified`, `record_sha256`, `vcs_commit` (`null` when the install records no commit) and `reason` (why it is not verified, else `null`). Older files do not have it and are read as before |
| `mode` | The patch mode |
| `common`, `cell`, `grid`, `random`, `whole_fov`, `filters`, `export`, `extraction`, `matching`, `normalization` | Every config field. A run folder's `cell.patch_size` is the fitted side; `common` holds no axes or labels (each patch's labels are in `patches.csv`) |
| `preprocessing` | `run` (the run folder), `manifest_sha256` (of its `run_manifest.json`) and `layout`: the `image` and `mask` axes the arrays were read in (plus `images`, per image path, when the layouts differ) |
| `mask_conversions` | The mask conversions the run's resolver recorded (`mask_id`, `conversion`, `connectivity`, `labeller`); `[]` when none |
| `normalization_inputs` | With normalization: `plane_histograms_content_sha256`, `schema_version`, `manifest_used`, `manifest_version`, `preprocessing_version`, and `description_sha256` at the `biological_repeat` scope |
| `normalization_settings` | With normalization: the normalization brick's settings (`image_type`, `method`, `percentile`, `consistency`, `scope`, `pooling`, `per_time_point`, `partial_channels`) |
| `patch_size_fit` | Cell mode with `patch_size = "auto"` on a run folder: `setting`, `object_set`, `extent`, `plane`, `label_id`, `n_objects`, `n_planes` |

`run_config.json` is a record of the run, not a settings file, but `load_settings` reads it as
settings.

---

## Typed refusals

Per-plane data refusals have their own exception types, exported from `cellpatcher`
(`cellpatcher.errors`), so a caller can record a refused plane without parsing messages. All derive
from `CellPatcherRefusal`, a `ValueError`, and are picklable.

| Exception | Raised when | Attributes |
| --- | --- | --- |
| `CellPatcherRefusal` | Base class; not raised itself | — |
| `SamplingExhaustedError` | `random` mode with a non-empty sampling mask ran out of attempts before `n_patches` draws | `requested`, `collected`, `attempts` |
| `LabelRangeError` | A cell-mode mask holds a negative label or one above the int32 maximum | `label` |
| `ZStackNotSupportedError` | An image or mask has more than one Z plane, whatever `z_policy` says | `axis`, `length` |

A caught refusal is not a measurement: no patch, fill value or fallback stands in for the refused
plane.
