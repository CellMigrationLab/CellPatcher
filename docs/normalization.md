# Normalization with the preprocessing statistics

> See also: [Docs map](README.md) · [Quick start](quick_start.md) · [Preprocessing](preprocessing.md) · [Config reference](configuration_reference.md) · [Normalization contract](normalization_contract.md)

Microscopy intensities differ between images, days and microscopes for technical reasons
(illumination, exposure, detector gain, bleaching). Normalization puts patches on comparable
intensity scales before feature extraction or deep learning. CellPatcher normalizes patches
with the per-plane intensity statistics computed once by the MorphoBricks
[preprocessing brick](https://github.com/CellMigrationLab/morphobricks-preprocessing), so
parameters can be pooled over any group of images without reading the images again.

Normalization is **optional and off by default**. With it off, CellPatcher patches exactly as
before.

## The workflow

1. **Install** CellPatcher: the preprocessing (v0.10.0) and normalization (v0.10.0) bricks are core
   dependencies. OME-Zarr images need the optional extra `pip install "cellpatcher[zarr]"` (the
   notebook's first cell installs it on Google Colab).
2. **Describe the experiment and run the preprocessing notebook** on your experiment folder: publish
   its experiment description (`morphobricks.toml`: conditions, biological and technical repeats,
   channels), then run. It writes `plane_histograms.parquet` and `run_manifest.json` to an output folder
   next to the experiment. Every run needs a published description: CellPatcher refuses a run
   without one (`A_DESCRIPTION_REQUIRED`, Spec ADR 0002 AR10).
3. **Run CellPatcher on that preprocessing run** (`run_folder`, `cellpatcher run` or the notebook,
   given its output folder) with normalization enabled. Since v0.2.0 a folder or tree run reads every image, and the CSV
   scopes read the run's own table, through the run (`RunInputs`): `plane_histograms` may be left
   unset. Before any patch is normalized, CellPatcher checks that every image still matches the
   statistics (see [Checks](#checks-and-messages)).

In the CellPatcher notebook (v0.2), normalization is the **Normalization** card of step 2:
**Normalize the patches**, **Statistics from** (biological repeat, FOV, plane or patch), the
method and percentiles, **Normalize each time point separately**, and whether the files hold
normalized or raw values. The image type is the one the experiment description declares for
the run's images (`Fov.image_type`: RGB, or ordinary channels, normalized per channel as
fluorescence). **Show parameters per group** (biological-repeat, FOV and plane scopes)
lists the offset and scale of every group and channel of the run's table before anything is
patched, the ones the patches get (`cellpatcher.notebook_session.group_parameters_of_run`, which
calls `cellpatcher.normalization.group_parameters`); a group that cannot be normalized (no finite
pixels, zero spread) is shown in red, as it would stop the run. The preview of step 3 shows the
normalized patches of one image and, for the first four, the same patch without and with
normalization beside its intensity histogram (`Preview.before_after`: the image is patched with
normalization off and on, the patches paired by `patch_id`, and each histogram binned by the
normalization brick's `compute_plane_histogram`).

In Python:

```python
from cellpatcher import load_settings, run_folder, update_settings

settings = update_settings(load_settings(), {
    "grid": {"tile_size": 128},
    "common": {
        "mode": "grid",
        "t_policy": "all",               # one patch per T frame (needed for time series)
        "normalization": {
            "enabled": True,             # the CSV scopes read the run's own plane_histograms.parquet
            "method": "percentile",      # 1st-99.8th percentile range (default)
            "scope": "fov",              # the default is "biological_repeat" since v0.10.0
        },
    },
})
# The preprocessing run: every image is read through it, in the roles it recorded (no axes here).
result = run_folder("./experiment_MorphoBricks_Preprocessing", settings=settings)
```

The same on the command line: `cellpatcher run ./experiment_MorphoBricks_Preprocessing --set common.mode=grid
--set grid.tile_size=128 --set common.t_policy=all --set common.normalization.enabled=true --set
common.normalization.scope=fov`.

## What normalization does

Each patch is turned into `(pixels - offset) / scale`, **per channel**, as 32-bit floats,
**without clipping** (values outside 0–1, or far from 0 for z-scores, are kept). The offset and
scale come from one of four methods, applied to the pooled intensities of the chosen scope:

| `method` | Offset | Scale | Use it for |
|---|---|---|---|
| `"percentile"` (default) | low percentile (default 1) | high (default 99.8) − low | Robust 0–1 scaling, ignoring a few saturated or dead pixels |
| `"minmax"` | minimum | maximum − minimum | Exact 0–1 scaling of the full range (sensitive to outliers) |
| `"zscore"` | mean | standard deviation | Centring and scaling for statistics or models expecting z-scores |
| `"robust_zscore"` | median | MAD × 1.4826 | Z-scores that resist outliers |

**RGB images** (`image_type="rgb"`, for example brightfield histology): the three colour
channels are normalized together with StarDist's percentile method, which is the only method
offered. One offset and scale come from the R, G and B pixels pooled together, so the colours
keep their balance; the result equals `csbdeep.utils.normalize(x, 1, 99.8, axis=(0, 1, 2))`.
The images must have three 8- or 16-bit channels, kept in one patch
(`extraction.split_channels=False`). **CellPatcher supports RGB images** (experiment-v1 §4.4b,
P24): a unit the experiment description declares `image_type = "rgb"` is patched with its three
channels in one patch and normalized as above. The image type is the one the description declares
for each image (`Fov.image_type` through `RunInputs`; an ordinary channel unit is
`"fluorescence"`), at every normalization scope. The declared type wins: a
`normalization.image_type` that contradicts it is refused (`image_type_differs`, naming both),
never used in its place.

The pipeline order is generate → filter → extract → **normalize** → mask → resize → export:
filters (`min_mean_intensity`, foreground thresholds) still see raw values, `mask_fill_value`
is in normalized units (`NaN` works), and resizing works on the normalized values.

## Choosing a scope

`scope` decides which pixels the parameters come from. Every group gets its own parameters, and
channels never share parameters (except the three channels of an RGB image).

| `scope` | Parameters from | Typical use |
|---|---|---|
| `"biological_repeat"` (default) | One biological repeat in every condition, all its wells or dishes together | Correct day-to-day differences while keeping the differences between conditions |
| `"fov"` | All Z and T planes of the patch's source image (one field of view) | Correct per-image differences (exposure, illumination) |
| `"plane"` | The patch's own Z and T plane of its source image | Correct differences between planes of one image (for example photobleaching over time) |
| `"patch"` | The patch's own pixels | Cell-level normalization; no preprocessing table needed |

These are the scope words every MorphoBricks brick shares (normalization v0.9.0, Spec ADR 0011).
**Since v0.10.0 the default is `"biological_repeat"`** (it was `"image"`): a config, settings
file or notebook that relied on the default now pools each repeat group across conditions. Write
`scope="fov"` for the former behaviour. The old word `"image"` is read as `"fov"` everywhere (a
setting, a settings or config file, a `run_config.json`, a `patches.csv` row), with a
`DeprecationWarning`, and is never written.

- **`biological_repeat` keeps the differences between conditions and removes the differences
  between repeats.** The repeats are paired across conditions by the run's published experiment
  description (each image's `repeat_group`, read through `RunInputs`; the derived
  `experiment_design.csv` is an output and never read back, owner decision of 2026-11-10), where
  you also confirm that each repeat was prepared and acquired under the same circumstances; an
  image without a repeat group stops the run before reading any image. `pooling="conditions"` weighs every condition of a repeat equally instead of every
  pixel (`"pixels"`, the default).
- The former `"condition"` and `"technical_repeat"` scopes were removed (October 2026): they
  put conditions, or wells, on the same scale and so removed real differences. Patches
  exported with them still load.
- **Background:** the repeat, fov and plane scopes use whole planes, so in sparse images
  the parameters describe the background more than the cells. For parameters from the cells
  only, use `scope="patch"` with `patch_region="mask"`.
- **Time series:** `per_time_point=True` gives every time point its own parameters (for
  example to compensate photobleaching).
- **Patch regions** (`scope="patch"`): `"mask"` uses the pixels of the patch's own object
  (Cell mode), `"bbox"` all pixels of the object's bounding box whatever the patch size, and
  `"patch"` all pixels of the patch. Padding added by `pad_mode="constant"` is never used.
  `"mask"` and `"bbox"` use the patch labels of the object set: a file run's `binary` mask is read as
  its computed labels (`RunInputs.read_objects`, Spec ADR 0005), so they apply; in memory an object set
  is integer labels (a boolean array is refused, `A_MASK_NOT_INSTANCES`).
  A patch without any intensity spread (for example an empty background tile, or for robust
  z-score a patch where more than half the pixels share one value) cannot be normalized from
  its own pixels: it is **discarded** and listed in a warning. An RGB patch without spread is
  kept and becomes zeros, as in StarDist.

## Stacks, channels and OME-Zarr images

- **Z-stacks and time series:** normalization needs one plane per patch. A file run never has Z>1
  (preprocessing v0.4.0 refuses it, `docs/preprocessing.md`); an in-memory array with Z>1 is refused too. Set
  `common.t_policy` to `"all"` (one patch per frame), `"first"` or `"select"`; `"keep"` along T stops
  the run. Z is separate: Z=1 passes (`z_policy` names or returns that one plane), Z>1 is refused whatever
  `z_policy` says (issue #83); project or select first with `convert --project` in morphobricks-preprocessing.
- **Channels** may be kept together in one patch (each channel gets its own parameters, listed
  in channel order) or split with `extraction.split_channels=True`, or a list of canonical channel IDs
  (`["DNA", ...]`, never positions) for only those channels. A single-channel patch keeps the parameters of its channel in the image's
  group, so selecting channels never changes their values.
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
| `normalization_group` | the repeat group (e.g. `2026_01_01`), the image (e.g. `control/2026_01_01/a.tif`), or `<image>::<patch_id>` for the patch scope (`::t=<t>` with `per_time_point`) |
| `normalization_exact` | `true` for exact parameters (8- and 16-bit images), `false` for histogram approximations (float images) |
| `normalization_parameters_version` | `2`: the parameter columns of normalization v0.5.0 (rows without it, written before, are refused on load: run CellPatcher again) |
| `normalization_channels` | the patch's channel IDs in its own C order, `;`-separated (`ACTIN;DNA`); each channel is normalized with the pair of its ID, never by position |
| `Normalization_Offset_<ID>`, `Normalization_Scale_<ID>` | the offset and scale of channel ID `<ID>` (the run's description's ID; for in-memory images without IDs, `C<i>` by position, or `R`, `G`, `B` for RGB), one pair per channel ID in sorted order; a split-channel patch fills only its own channel's pair |

`run_config.json` records the normalization settings and which statistics were used
(`normalization_inputs`: the table's content digest (`plane_histograms_content_sha256`, Spec ADR 0008) and schema version as the run's manifest records them,
the manifest version, and the preprocessing package version), and for the image and patch scopes the normalization brick's
own settings (`normalization_settings`).

## Getting the patches

| You want | Do |
|---|---|
| Normalized files (default) | `export.enabled=True`: float32 `.tif`/`.npy` files |
| Raw files plus parameters (smaller, reversible) | `normalization.export_values="raw"`; read them back normalized with `cellpatcher.iter_exported_patches("patches.csv")` or `ExportedPatchTorchDataset`, which apply each row's offset and scale |
| Arrays in memory | `common.extract_arrays=True` (stops above `normalization.memory_limit`, 4 GiB by default) |
| One patch at a time (large datasets) | Run with `extract_arrays=False`, then `cellpatcher.iter_run_patch_arrays(patches, config)` for a folder or tree run (read through its preprocessing run), or `cellpatcher.iter_patch_arrays(patches, images, config)` for `run_patching`'s arrays; `PatchTorchDataset(images, patches, config=config)` for PyTorch (arrays) |

All of these give the same arrays for the same settings.

```python
from cellpatcher import iter_exported_patches

for row, patch in iter_exported_patches("./patches/patches.csv"):
    ...  # normalized float32 array, whatever export_values was
```

## Checks and messages

Every problem stops the run with a plain-language message listing the affected images or
planes and what to do:

| Message | Meaning and fix |
|---|---|
| *RUN_FOLDER_UNRECORDED: ... image(s) or mask(s) were added since the run* | Since preprocessing v0.4.0rc2: images or masks were added to the experiment (or masks folder) after the run. None is left out: run preprocessing again on the experiment as it is, or exclude the images there. |
| *... the zarr package is not installed* (`zarr_extra_missing`) | The run holds OME-Zarr images: `pip install "cellpatcher[zarr]"`. |
| *RUN_FOLDER_NOT_A_RUN*, *RUN_FOLDER_VERSION*, *RUN_FOLDER_STALE*, *RUN_FOLDER_MOVED*, *RUN_FOLDER_LAYOUT*, *RUN_FOLDER_BUSY* | The preprocessing brick's `RunInputs` refuses the run (since v0.2.0). CellPatcher passes the refusal on unchanged (Spec ADR 0007, owner decision of 1 December 2026): its code is the issue's code, its message the issue's message, with no advice of CellPatcher's; the message says what to do. `RUN_FOLDER_NOT_A_RUN`: no `run_manifest.json` next to the table; `RUN_FOLDER_VERSION`: a run manifest or table of another version, such as a run written before preprocessing v0.4.0; `RUN_FOLDER_STALE`: a table, description, image or mask changed or gone since the run; `RUN_FOLDER_MOVED`: none of the run's images (or masks) where CellPatcher reads them. An experiment only moved or copied (times kept) since its run is read where it is now when CellPatcher is given that folder and its masks folder (since CP-2a). `preprocessing_run_refused` remains for a refusal without a `RUN_FOLDER_*` code, and for a run whose manifest changed while CellPatcher read it. |
| *RUN_FOLDER_STOPPED: the preprocessing run in ... stopped with ...* (`RUN_FOLDER_STOPPED`), then preprocessing's own errors | Since preprocessing v0.7.0 (issue #126): preprocessing stopped in that folder without writing a run, for example Spec `v29` (RGB units beside fluorescence units, `R_HETEROGENEOUS_LAYOUT_NOT_ENABLED`). CellPatcher passes preprocessing's `RunStoppedError` on unchanged (its code and message, then the stopped run's errors with their codes, messages, paths and suggested actions, in order; Spec ADR 0005) and adds no advice of its own: do what those errors say. A report preprocessing cannot read there is `RUN_FOLDER_REPORT_UNREADABLE`, and a report of another version `RUN_FOLDER_VERSION` (Spec ADR 0007, revision R3), each naming the report, also unchanged. CellPatcher never reads `discovery_report.json`. A folder with neither a run nor a stopped run's report is `RUN_FOLDER_NOT_A_RUN` (give a written run, or run preprocessing first). |
| *No published experiment description (morphobricks.toml) was found in ...* (`A_DESCRIPTION_REQUIRED`) | Every run needs one (Spec ADR 0002 AR10): describe the experiment and publish its description in the preprocessing notebook, run preprocessing again and give CellPatcher that run. CellPatcher passes preprocessing's refusal on unchanged (Spec ADR 0007, owner decision of 1 December 2026): its code and message, naming the run folder, with no advice of CellPatcher's. |
| `A_DRAFT_REFUSED` | The run's published description holds an unconfirmed repeat (experiment-v1 §8). Confirm it in the preprocessing notebook and publish the description again. Passed on unchanged, like `A_DESCRIPTION_REQUIRED`. |
| *normalization.plane_histograms/manifest names ...* (`not_the_run_output`) | Only the run's own files, unrenamed in its output folder, are read. Give that folder's `plane_histograms.parquet` (and leave `manifest` empty). |
| *... these images of the run have no repeat group* (`missing_repeat_group`) / *... several repeat groups to the images of one condition and biological-repeat folder* (`repeat_group_conflict`) | The `biological_repeat` scope pools the repeat groups of the run's description: run preprocessing again with its published description. `normalization.experiment_design` was removed (the derived `experiment_design.csv` is never read). |
| *... image(s) found by CellPatcher have no rows in plane_histograms.parquet* | In-memory runs: images whose `source_relative_path` the run has no rows for. Folder and tree runs patch only the run's images (since CP-2a); an image added after the run is refused as `unrecorded_files` (since preprocessing v0.4.0rc2). Run the preprocessing again, or use the patch scope. |
| *... changed after the preprocessing brick read them* / *... the images changed after the preprocessing run* | An image's size, time or pixel values differ from the statistics. Run the preprocessing again. |
| *... other condition, biological repeat or technical repeat labels* | CellPatcher and the preprocessing read different folder levels: give both the same experiment folder. |
| *... another position_id than their rows* | A `position_id` given in `image_metadata` is not the one the preprocessing recorded (the image name). Leave it to the image name, or give the recorded one. |
| *... another role than the axis mapping confirmed in the preprocessing brick* | In-memory runs: `common.image_axes` differs from the axes confirmed in the preprocessing notebook. (Folder and tree runs take the run's roles and declare no axes.) |
| *Normalization needs one plane per patch* | Set `t_policy` to `"all"`, `"first"` or `"select"`. A Z axis longer than 1 is refused (Z>1 is never patched, issue #83): project or select it first with `convert --project` in morphobricks-preprocessing. |
| *... cannot be computed for N group(s)* | A group has no finite pixels or no intensity spread: choose a larger scope or another method. Or `A_SCOPE_INCOMPLETE`: a channel only some planes of the group have (Spec fixture `v17`), never fitted over part of the group nor filled in: choose groups whose planes all have it (the fov scope), leave the channel out, or opt in with `normalization.partial_channels="planes_with_channel"` (the channel pooled over the planes that have it, recorded in `run_config.json`). Folder and tree runs check every group of the planes they patch for it from `plane_histograms.parquet` when the run is opened, so this one stops them before any image is read or any file written (issue #107); no finite pixels and zero spread are found by the patching. |
| *Keeping the normalized patches in memory needs about ...* | Use `iter_patch_arrays`, export to files, or raise `normalization.memory_limit`. |
| *Reading the OME-Zarr image ... needs the zarr package* | `pip install "cellpatcher[zarr]"`. |

Warnings (the run continues): parameters that are approximations, background in group
statistics, the `biological_repeat` scope (what it keeps and removes), repeat groups without
images from some condition, and patches discarded for having no intensity spread. Before
v0.2.0 a CSV scope without `run_manifest.json` only warned; it is refused now (above).

The exact rules are in the [normalization contract](normalization_contract.md); the reasons
behind them are in the [plan](plan.md).
