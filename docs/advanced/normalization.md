# Normalization with the preprocessing statistics

> See also: [Docs map](README.md) · [Quick start](quick_start.md) · [Preprocessing](preprocessing.md) · [Config reference](configuration_reference.md) · [Normalization contract](normalization_contract.md)

Microscopy intensities differ between images, days and microscopes for technical reasons
(illumination, exposure, detector gain, bleaching). Normalization puts patches on comparable
intensity scales before feature extraction or deep learning. CellPatcher normalizes patches
with the per-plane intensity statistics computed once by the MorphoBricks
[preprocessing brick](https://github.com/CellMigrationLab/morphobricks-preprocessing), so
parameters can be pooled over any group of images without reading the images again.

Normalization is **optional and off by default**. With it off, patches keep their raw values.

## The workflow

1. **Install** CellPatcher: the preprocessing (the alpha v0.12.0a2, commit 4f77b36) and
   normalization (the alpha v0.13.0a1, commit de3e2a9, the one that preprocessing commit pins; each commit replaced by its tag at
   release) bricks are core dependencies. OME-Zarr images need the optional extra `pip install "cellpatcher[zarr]"` (the
   notebook's first cell installs it on Google Colab).
2. **Describe the experiment and run the preprocessing notebook** on your experiment folder: publish
   its experiment description (`morphobricks.toml`: conditions, biological and technical repeats,
   channels), then run. It writes `plane_histograms.parquet` and `run_manifest.json` to a run folder
   next to the experiment (by default `<experiment>_MorphoBricks_Preprocessing`). CellPatcher
   refuses a run without a published description (`A_DESCRIPTION_REQUIRED`).
3. **Turn normalization on in the settings and patch the run folder.** CellPatcher reads every
   image, and the run's own `plane_histograms.parquet`, through the run: you give no table path.
   Before any patch is normalized, CellPatcher checks that every image still matches the
   statistics (see [Checks and messages](#checks-and-messages)).

### With a settings file

Make a settings file with `cellpatcher settings -o cellpatcher.toml --mode grid` and set the
`normalization` entry of `[common]`, or write only what differs from the defaults:

```toml
settings_version = 1

[common]
mode = "grid"
t_policy = "all"          # one patch per time point (needed for time series)

[common.normalization]
enabled = true
method = "percentile"     # 1st-99.8th percentile range (the default)
scope = "fov"             # the default is "biological_repeat"

[grid]
tile_size = 128
```

Then patch the run folder:

```bash
cellpatcher run ./experiment_MorphoBricks_Preprocessing --settings cellpatcher.toml
```

Without a file, give the same changes with `--set`:

```bash
cellpatcher run ./experiment_MorphoBricks_Preprocessing --set 'common.mode="grid"' --set grid.tile_size=128 \
    --set 'common.t_policy="all"' --set common.normalization.enabled=true --set 'common.normalization.scope="fov"'
```

In Python, `run_folder` takes the same file or settings:

```python
from cellpatcher import load_settings, run_folder, update_settings

settings = load_settings("cellpatcher.toml")
settings = update_settings(settings, {"common": {"normalization": {"scope": "plane"}}})  # optional change
result = run_folder("./experiment_MorphoBricks_Preprocessing", settings=settings)
```

The output folder (by default `<run folder>__cellpatcher`) holds `patches.csv` with the
normalization columns (see [What is recorded](#what-is-recorded)) and the normalized patch files.

### In the notebook

Normalization is the **Normalization** card of step 2: **Normalize the patches**, **Statistics
from** (biological repeat, FOV, plane or patch), the method and percentiles, **Normalize each time
point separately**, and whether the files hold normalized or raw values. The image type is the one
the experiment description declares for the run's images (`Fov.image_type`: RGB, or ordinary
channels, normalized per channel as fluorescence).

**Show parameters per group** (biological-repeat, FOV and plane scopes) lists the offset and scale
of every group and channel of the run's table before anything is patched, the ones the patches get
(`cellpatcher.notebook_session.group_parameters_of_run`, which calls
`cellpatcher.normalization.group_parameters`). A group that cannot be normalized (no finite pixels,
zero spread) is shown in red, as it would stop the run. The preview of step 3 shows the normalized
patches of one image and, for the first four, the same patch without and with normalization beside
its intensity histogram (`Preview.before_after`: the image is patched with normalization off and on,
the patches paired by `patch_id`, and each histogram binned by the normalization brick's
`compute_plane_histogram`).

### In memory

`run_patching` takes the same settings for arrays held in memory. Without a preprocessing run, use
the patch scope, which needs no statistics table:

```python
from cellpatcher import load_settings, run_patching, update_settings

settings = update_settings(load_settings(mode="grid"), {
    "grid": {"tile_size": 128},
    "common": {"normalization": {"enabled": True, "scope": "patch"}},
})
result = run_patching([image], settings=settings, image_metadata=[{"image_file": "a.tif"}])
result.patch_arrays  # normalized float32 arrays
```

The table scopes in memory need the run's table, which is not a setting: give
`config=CellPatcherConfig(...)` with `normalization.plane_histograms` instead (see the
[Config reference](configuration_reference.md)).

## What normalization does

Each patch is turned into `(pixels - offset) / scale`, **per channel**, as 32-bit floats,
**without clipping** unless `normalization.clip` is set (values outside 0–1, or far from 0 for z-scores, are kept). The offset and
scale come from one of four methods, applied to the pooled intensities of the chosen scope:

| `method` | Offset | Scale | Use it for |
|---|---|---|---|
| `"percentile"` (default) | low percentile (default 1) | high (default 99.8) − low | Robust 0–1 scaling, ignoring a few saturated or dead pixels |
| `"minmax"` | minimum | maximum − minimum | Exact 0–1 scaling of the full range (sensitive to outliers) |
| `"zscore"` | mean | standard deviation | Centring and scaling for statistics or models expecting z-scores |
| `"robust_zscore"` | median | MAD × 1.4826 | Z-scores that resist outliers |

**RGB images** (for example brightfield histology): a unit the experiment description declares
`image_type = "rgb"` is patched with its three channels in one patch, normalized together with
StarDist's percentile method, the only method offered. One offset and scale come from the R, G and B
pixels pooled together, so the colours keep their balance; the result equals
`csbdeep.utils.normalize(x, 1, 99.8, axis=(0, 1, 2))`. The images must have three 8- or 16-bit
channels, kept in one patch (`extraction.split_channels=False`).

The image type is the one the description declares for each image (`Fov.image_type`; an ordinary
channel unit is `"fluorescence"`), at every scope. The declared type wins: a
`normalization.image_type` that contradicts it is refused (`image_type_differs`, naming both).

The pipeline order is generate → filter → extract → **normalize** → mask → resize → export:
filters (`min_mean_intensity`, foreground thresholds) still see raw values, `mask_fill_value`
is in normalized units (`NaN` works), and resizing works on the normalized values.

## Choosing a scope

`scope` decides which pixels the parameters come from. Every group gets its own parameters, and
channels never share parameters (except the three channels of an RGB image).

| `scope` | Parameters from | Typical use |
|---|---|---|
| `"biological_repeat"` (default) | One biological repeat in every condition, all its wells or dishes together | Reduce day-to-day differences while keeping the differences between conditions |
| `"fov"` | All Z and T planes of the patch's source image (one field of view) | Correct per-image differences (exposure, illumination) |
| `"plane"` | The patch's own Z and T plane of its source image | Correct differences between planes of one image (for example photobleaching over time) |
| `"patch"` | The patch's own pixels | Cell-level normalization; no preprocessing table needed |

These are the scope words every MorphoBricks brick shares. The old word `"image"` is read as
`"fov"` (in a setting, a settings or config file, a `run_config.json` or a `patches.csv` row), with
a `DeprecationWarning`, and is never written.

- **`biological_repeat` applies one rescaling per biological repeat, shared by its conditions,
  which reduces intensity differences between repeats but does not guarantee they vanish;**
  differences between the conditions of a repeat are not rescaled away. The repeats are paired across conditions by the run's published experiment
  description (each image's `repeat_group`; the derived `experiment_design.csv` is never read), where
  you also confirm that each repeat was prepared and acquired under the same circumstances. An
  image without a repeat group stops the run before any image is read. `pooling="conditions"` weighs
  every condition of a repeat equally instead of every pixel (`"pixels"`, the default).
- There is no condition or technical-repeat scope: it would put conditions, or wells, on the same
  scale and so remove real differences. Tables exported with these former scopes are refused by `read_patch_table` and by the raw-value
  readers: run CellPatcher again.
- **Background:** the biological-repeat, fov and plane scopes use whole planes, so in sparse images
  the parameters describe the background more than the cells. For parameters from the cells
  only, use `scope="patch"` with `patch_region="mask"`.
- **Time series:** `per_time_point=True` gives every time point its own parameters (for
  example to compensate photobleaching).
- **Patch regions** (`scope="patch"`): `"mask"` uses the pixels of the patch's own object
  (cell mode), `"bbox"` all pixels of the object's bounding box whatever the patch size, and
  `"patch"` all pixels of the patch. Padding added by `pad_mode="constant"` is never used.
  `"mask"` and `"bbox"` use the labels of the object set: a run's `binary` mask is read as its
  computed labels (`RunInputs.read_objects`), so they apply; in memory an object set is integer
  labels (a boolean array is refused, `A_MASK_NOT_INSTANCES`).
  A patch without any intensity spread (for example an empty background tile, or for robust
  z-score a patch where more than half the pixels share one value) cannot be normalized from
  its own pixels: it is **discarded** and listed in a warning. In memory, `PatchingResult.discarded`
  has a record of every one: `patch_id`, `object_set`, `label_id` (None outside cell mode) and
  `reason` (`zero_intensity_spread` or `no_finite_pixels`); no file holds them. An RGB patch without spread is
  kept and becomes zeros, as in StarDist.

## Stacks, channels and OME-Zarr images

- **Z-stacks and time series:** normalization needs one plane per patch. Set `common.t_policy` to
  `"all"` (one patch per time point), `"first"` or `"select"`; `"keep"` along T stops the run. Z
  must have one plane: `z_policy` (`keep`, `all`, `first` or `select`) names that plane, and an
  image with more than one Z plane is refused whatever `z_policy` says. The preprocessing run
  refuses Z>1 too: project or select the Z planes first with `convert --project` in
  morphobricks-preprocessing.
- **Channels** may be kept together in one patch (each channel gets its own parameters, listed
  in channel order) or split with `extraction.split_channels=True`, or a list of canonical channel IDs
  (`["DNA", ...]`, never positions) for only those channels. A single-channel patch keeps the
  parameters of its channel in the image's group, so selecting channels never changes their values.
- **OME-Zarr images** (folders ending in `.zarr`) are read like TIFF files; their masks can be a
  mask folder or the label images inside them, as the preprocessing run paired them (a label
  image's type is its name: `matching.mask_type`).

## What is recorded

Every exported patch records its normalization in `patches.csv`, so it can be reproduced and
undone:

| Column | Meaning |
|---|---|
| `normalization_method` | e.g. `percentile 1-99.8`, `min-max`, `z-score`, `robust z-score` |
| `normalization_scope` | the scope used |
| `normalization_group` | the repeat group (e.g. `2026_01_01`), the image (e.g. `control/2026_01_01/a.tif`), the plane (e.g. `control/2026_01_01/a.tif::z=0,t=0`) for the plane scope, or `<image>::<patch_id>` for the patch scope (`::t=<t>` with `per_time_point`) |
| `normalization_exact` | `true` for exact parameters (8- and 16-bit images), `false` for histogram approximations (float images) |
| `normalization_parameters_version` | `2` (rows without it are refused on load: run CellPatcher again) |
| `normalization_channels` | the patch's channel IDs in its own C order, `;`-separated (`ACTIN;DNA`) |
| `Normalization_Offset_<ID>`, `Normalization_Scale_<ID>` | the offset and scale of channel ID `<ID>`, one pair per channel ID in sorted order |

Each channel is normalized with the pair of its ID, never by position. `<ID>` is the channel ID of
the run's description; for in-memory images without IDs it is `C<i>` by position, or `R`, `G`, `B`
for RGB. A split-channel patch fills only its own channel's pair.

`run_config.json` records, whenever normalization is on:

- `normalization`: the normalization settings;
- `normalization_settings`: the normalization brick's own settings, for every scope;
- `normalization_inputs` (the table scopes): which statistics were used, i.e. the table's content
  digest (`plane_histograms_content_sha256`) and schema version as the run's manifest records them,
  the manifest version and the preprocessing package version.

## Getting the patches

| You want | Do |
|---|---|
| Normalized files (default) | Patch the run folder: float32 `.tif`/`.npy` files |
| Raw files plus parameters (smaller, reversible) | `normalization.export_values = "raw"`; read them back normalized with `iter_exported_patches` or `ExportedPatchTorchDataset` |
| Arrays in memory | `run_patching` keeps them in `result.patch_arrays` (stops above `normalization.memory_limit`, 4 GiB by default) |
| One patch at a time (large datasets) | `iter_run_patch_arrays(patches, config)` for a run folder's patches (read again through the run); `iter_patch_arrays(patches, images, config)` or `PatchTorchDataset(images, patches, config=config)` for arrays |

All of these give the same arrays for the same settings. The exported-file readers apply each
row's offset and scale, whatever `export_values` was:

```python
from cellpatcher import iter_exported_patches

for row, patch in iter_exported_patches("./experiment_MorphoBricks_Preprocessing__cellpatcher/patches.csv"):
    ...  # normalized float32 array
```

One patch at a time, read again through the run:

```python
from cellpatcher import iter_run_patch_arrays, read_patch_table
from cellpatcher.run_config_file import config_from_dict

patches, run_config = read_patch_table("./experiment_MorphoBricks_Preprocessing__cellpatcher/patches.csv")
for patch, array in iter_run_patch_arrays(patches, config_from_dict(run_config)):
    ...  # one normalized patch at a time
```

## Checks and messages

Every problem stops the run with a plain-language message listing the affected images or
planes and what to do:

| Message | Meaning and fix |
|---|---|
| *RUN_FOLDER_UNRECORDED: ... image(s) or mask(s) were added since the run* | Images or masks were added to the experiment (or masks folder) after the run. Run preprocessing again on the experiment as it is, or exclude the images there. |
| *... the zarr package is not installed* (`zarr_extra_missing`) | The run holds OME-Zarr images: `pip install "cellpatcher[zarr]"`. |
| *RUN_FOLDER_NOT_A_RUN*, *RUN_FOLDER_VERSION*, *RUN_FOLDER_STALE*, *RUN_FOLDER_MOVED*, *RUN_FOLDER_LAYOUT*, *RUN_FOLDER_BUSY* | The preprocessing brick refuses the run. CellPatcher passes the refusal on unchanged; its message says what to do. See below. |
| *RUN_FOLDER_STOPPED: the preprocessing run in ... stopped with ...*, then preprocessing's own errors | Preprocessing stopped in that folder without writing a run. Do what those errors say. See below. |
| *No published experiment description (morphobricks.toml) was found in ...* (`A_DESCRIPTION_REQUIRED`) | Describe the experiment and publish its description in the preprocessing notebook, run preprocessing again and give CellPatcher that run. |
| `A_DRAFT_REFUSED` | The run's published description holds an unconfirmed repeat. Confirm it in the preprocessing notebook and publish the description again. |
| *normalization.plane_histograms/manifest names ...* (`not_the_run_output`) | In memory: only the run's own files, unrenamed in its folder, are read. Give that folder's `plane_histograms.parquet` (and leave `manifest` empty). |
| *... these images of the run have no repeat group* (`missing_repeat_group`) / *... several repeat groups to the images of one condition and biological-repeat folder* (`repeat_group_conflict`) | The `biological_repeat` scope pools the repeat groups of the run's description: run preprocessing again with its published description. |
| *... image(s) found by CellPatcher have no rows in plane_histograms.parquet* | In memory: images whose `source_relative_path` the run has no rows for. Run the preprocessing again, or use the patch scope. (A run folder patches only the run's images.) |
| *... changed after the preprocessing brick read them* / *... the images changed after the preprocessing run* | An image's size, time or pixel values differ from the statistics. Run the preprocessing again. |
| *... other condition, biological repeat or technical repeat labels* | CellPatcher and the preprocessing read different folder levels: give both the same experiment folder. |
| *... another position_id than their rows* | A `position_id` given in `image_metadata` is not the one the preprocessing recorded (the image name). Leave it to the image name, or give the recorded one. |
| *... another role than the axis mapping confirmed in the preprocessing brick* | In memory: `common.image_axes` differs from the axes confirmed in the preprocessing notebook. (A run folder takes the run's roles.) |
| *Normalization needs one plane per patch* | Set `t_policy` to `"all"`, `"first"` or `"select"`. An image with more than one Z plane is refused: project or select it first with `convert --project` in morphobricks-preprocessing. |
| *... cannot be computed for N group(s)* | A group has no finite pixels or no intensity spread: choose a larger scope or another method. |
| `A_SCOPE_INCOMPLETE` | A channel only some planes of the group have. See below. |
| *Keeping the normalized patches in memory needs about ...* | Use `iter_patch_arrays`, export to files, or raise `normalization.memory_limit`. |
| *Reading the OME-Zarr image ... needs the zarr package* | `pip install "cellpatcher[zarr]"`. |

**Refusals of the run folder.** `RUN_FOLDER_NOT_A_RUN`: no `run_manifest.json` next to the table
(give a written run, or run preprocessing first); `RUN_FOLDER_VERSION`: a run manifest, table or
report of another version; `RUN_FOLDER_STALE`: a table, description, image or mask changed or gone
since the run; `RUN_FOLDER_MOVED`: none of the run's images (or masks) where CellPatcher reads them.
An experiment only moved or copied (times kept) since its run is read where it is now: give
`run_folder` its `experiment_root` and `masks_root` (`--experiment-root`, `--masks-root`).
Every refusal of preprocessing that has a code (`RUN_FOLDER_*`, `A_DESCRIPTION_REQUIRED`,
`A_DRAFT_REFUSED`, `masks_folder_not_found`, `manifest_section_digest_mismatch`, ...) keeps that code
and its message, with no advice added by CellPatcher. `preprocessing_run_refused` is CellPatcher's
own code, with its advice, for a refusal without a code or a run whose manifest changed while
CellPatcher read it.

**A stopped preprocessing run.** `RUN_FOLDER_STOPPED` is preprocessing's `RunStoppedError`, for
example RGB units beside fluorescence units (`R_HETEROGENEOUS_LAYOUT_NOT_ENABLED`). It is passed on
unchanged: its code and message, then the stopped run's errors with their codes, messages, paths and
suggested actions, in order. A report preprocessing cannot read is `RUN_FOLDER_REPORT_UNREADABLE`.
CellPatcher never reads `discovery_report.json`.

**A channel only some planes have** (`A_SCOPE_INCOMPLETE`) is never fitted over part of the group
nor filled in. Choose groups whose planes all have it (the fov scope), leave the channel out, or
opt in with `normalization.partial_channels = "planes_with_channel"` (the channel pooled over the
planes that have it, recorded in `run_config.json`). A run folder checks every group of the planes
it patches for this when the run is opened, so it stops before any image is read or any file
written; no finite pixels and zero spread are found while patching.

Warnings (the run continues): parameters that are approximations, background in group
statistics, the `biological_repeat` scope (what it keeps and removes), repeat groups without
images from some condition, and patches discarded for having no intensity spread.

The exact rules are in the [normalization contract](normalization_contract.md); the reasons
behind them are in the [plan](../developer/plan.md).
