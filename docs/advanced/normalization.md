# Normalization

> See also: [Docs map](README.md) · [Settings](configuration_reference.md#commonnormalization) · [Exact rules](normalization_contract.md) · [Decisions](../developer/plan.md)

Microscopy intensities differ between images, days and microscopes for technical reasons (illumination,
exposure, detector gain, bleaching). Normalization puts patches on comparable scales before a measurement or a
model depends on them. It is **off by default**: patches then keep their raw values.

CellPatcher uses the intensity statistics of each image plane that morphobricks-preprocessing wrote in the run
folder (`plane_histograms.parquet`), so a group of images shares its parameters without being read again. Before
any patch is normalized, it checks that every image still matches these statistics.

```python
from cellpatcher import load_settings, run_folder, update_settings

settings = update_settings(load_settings(mode="grid"), {
    "common": {"t_policy": "all", "normalization": {"enabled": True, "scope": "fov"}},  # default: "biological_repeat"
})
result = run_folder("experiment_MorphoBricks_Preprocessing", settings=settings)
```

On the command line, `--set common.normalization.enabled=true --set 'common.normalization.scope="fov"'`; in the
notebook, the **Normalization** card of step 2, where **Show parameters per group** lists the offsets and scales
before anything is patched. In memory, the patch scope needs no statistics:

```python
import numpy as np
from cellpatcher import load_settings, run_patching, update_settings

image = np.random.default_rng(0).integers(0, 4096, (256, 256), dtype=np.uint16)
settings = update_settings(load_settings(mode="grid"), {
    "common": {"normalization": {"enabled": True, "scope": "patch"}},
})
result = run_patching([image], settings=settings, image_metadata=[{"image_file": "a.tif"}])
print(result.patch_arrays[0].dtype)  # float32
```

The other scopes in memory need the run's table, which is not a setting: give `config=CellPatcherConfig(...)`
with `normalization.plane_histograms`, and each image's `source_relative_path`, `channel_ids` and labels in
`image_metadata`.

## Choosing a method

Each patch becomes `(pixels - offset) / scale`, per channel, as float32, not clipped unless you set `clip`.

| `method` | Offset | Scale | Use it for |
|---|---|---|---|
| `"percentile"` (default) | low percentile (default 1) | high (default 99.8) − low | Robust 0–1 scaling, ignoring a few saturated or dead pixels |
| `"minmax"` | minimum | maximum − minimum | Exact 0–1 scaling of the full range (sensitive to outliers) |
| `"zscore"` | mean | standard deviation | Centring and scaling for statistics or models expecting z-scores |
| `"robust_zscore"` | median | MAD × 1.4826 | Z-scores that resist outliers |

RGB images (for example brightfield histology) take StarDist's percentile method only: one offset and scale for
R, G and B together, so that the colours keep their balance ([rules](normalization_contract.md#6-methods)).

## Choosing a scope

`scope` decides which pixels the parameters come from. Every group gets its own parameters, and
channels never share parameters (except the three channels of an RGB image).

| `scope` | Parameters from | Typical use |
|---|---|---|
| `"biological_repeat"` (default) | A repeat group: one biological repeat of each condition, prepared and imaged together | Compare brightness between the conditions of one repeat group |
| `"fov"` | All Z and T planes of the patch's source image (one field of view) | Image models; not to compare brightness between images. Does not correct uneven illumination |
| `"plane"` | The patch's own Z and T plane of its source image | As `fov`; changes over time or depth (for example bleaching) are removed or reduced too |
| `"patch"` | The patch's own pixels | As `fov`; differences between patches are removed or reduced too. No preprocessing table needed |

- **Brightness** differences are kept between images that share a rescaling, and removed or reduced between
  images that do not. `biological_repeat` keeps those between the conditions **of one repeat group**, and reduces
  differences between repeat groups.
- **The repeats must be paired**, and prepared and imaged the same way within each group; the run's published
  description records both. If each condition has its own repeats (unpaired), every group holds one condition, and
  the difference between conditions is removed or reduced. To compare brightness then, leave normalization off,
  if all conditions were stained and imaged with the same settings. The run's warning
  `repeat_missing_conditions` may still advise "no action is needed": not so if you compare brightness.
- `pooling = "conditions"` weighs every condition of a repeat group equally instead of every pixel.
- There is no condition or technical-repeat scope: it would put conditions, or wells, on the same
  scale and so remove real differences.
- **Background:** the biological-repeat, fov and plane scopes use whole planes, so in sparse images
  the parameters describe the background more than the cells. For parameters from the cells
  only, use `scope = "patch"` with `patch_region = "mask"`.
- **Time series:** `per_time_point = true` gives every time point its own parameters (for
  example to compensate photobleaching).
- **Patches without intensity spread** (for example an empty tile) cannot be normalized from their own pixels at the
  patch scope: they are **discarded** and listed in a warning. In memory, `PatchingResult.discarded` records each one
  (`patch_id`, `object_set`, `label_id`, `reason`); no file does.

Normalization needs one plane per patch: for a time series set `common.t_policy` to `all`, `first` or `select`.
Channels may stay together in one patch or be split: each keeps the parameters of its channel ID. The parameters
of each patch are in the `normalization_*` and `Normalization_*` columns of
[`patches.csv`](../output-tables.md#patchescsv), and the settings and statistics used are in
[`run_config.json`](configuration_reference.md#run_configjson).

## Getting the patches

| You want | Do |
|---|---|
| Normalized files (default) | Patch the run folder: float32 `.tif`/`.npy` files |
| Raw files plus parameters (smaller, reversible) | `normalization.export_values = "raw"`; read them back normalized with `iter_exported_patches` or `ExportedPatchTorchDataset` |
| Arrays in memory | `run_patching` keeps them in `result.patch_arrays` (stops above `normalization.memory_limit`, 4 GiB by default) |
| One patch at a time (large datasets) | `iter_run_patch_arrays(patches, config)` for a run folder's patches (read again through the run); `iter_patch_arrays(patches, images, config)` or `PatchTorchDataset(images, patches, config=config)` for arrays |

All of these give the same arrays for the same settings (raw files of resized or masked patches up to float32
rounding). The exported-file readers check that every row names the same version 2 `run_config.json`
(`PatchTableError` otherwise), then normalize raw files with each row's offset and scale:

```python
from cellpatcher import iter_exported_patches

table = "experiment_MorphoBricks_Preprocessing__cellpatcher/patches.csv"
for row, patch in iter_exported_patches(table):
    print(row["patch_id"], patch.dtype)  # normalized float32 array
```

One patch at a time, read again through the run:

```python
from cellpatcher import iter_run_patch_arrays, read_patch_table
from cellpatcher.run_config_file import config_from_dict

patches, run_config = read_patch_table(table)
for patch, array in iter_run_patch_arrays(patches, config_from_dict(run_config)):
    print(patch.patch_id, array.shape)  # experiment_root=, masks_root= if the experiment moved
```

## Checks and messages

Every problem stops the run with a plain-language message listing the affected images or
planes and what to do:

| Message | Meaning and fix |
|---|---|
| *RUN_FOLDER_UNRECORDED: ... image(s) or mask(s) were added since the run* | Images or masks were added to the experiment (or masks folder) after the run. Run preprocessing again on the experiment as it is, or exclude the images there. |
| *... the zarr package is not installed* (`zarr_extra_missing`) | The run holds OME-Zarr images: install the [`zarr` extra](quick_start.md#installation-from-a-clone). |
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
| *Reading the OME-Zarr image ... needs the zarr package* | The same. |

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
