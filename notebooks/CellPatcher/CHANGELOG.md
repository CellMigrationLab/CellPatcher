# Changelog - CellPatcher

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.13.0] - 2026-12-27

### Changed
- Version updated from 0.12.0 to 0.13.0

**Commit Details:**
- Hash: [`9fe54b3d`](https://github.com/CellMigrationLab/CellPatcher/commit/9fe54b3df4308052dcd5524a9b812bb4e452e903)
- Author: guijacquemet
- Date: 2026-12-27 17:24:37 +0200
- Message: Merge pull request #225 from CellMigrationLab/claude/release-0.13.0

---
## [0.13.0] - 2026-12-27

### Added

- `cellpatcher.check_patch_descriptors(name, descriptors, shape)` checks a patch set that another program wrote, and
  names the first row it refuses and why.
- `PatchingResult.discarded` lists every patch that normalization discarded, with its `patch_id`, `object_set`, `label_id`
  and `reason` (`zero_intensity_spread` or `no_finite_pixels`).
- `run_config.json` records the CellPatcher that wrote it (`code.cellpatcher`: version, commit and verified identity).
- The notebooks' first cell warns when the installed CellPatcher is not the notebook's own version, and says what to do.

### Changed

- A refusal on the command line is first printed as text: what is wrong, then how to fix it. The JSON object is
  unchanged and stays the last line on stderr, for scripts (Spec ADR 0007). Needs the preprocessing with `refusal_text`.
- `run` ends by naming the file to open first, on stderr: `images.csv`.
- A run without masks is refused with the preprocessing commands that exist (it named `design`, which is gone).
- **Run folders made by preprocessing 0.11 are refused:** run preprocessing 0.12 again. CellPatcher needs
  morphobricks-preprocessing 0.12.0 and morphobricks-normalization 0.13.0. Outputs of CellPatcher 0.12 are not reused.
- **Random patches change for some runs.** Random mode on a run folder samples the whole image unless a mask is named:
  it samples inside a mask only when `common.matching.mask_type` is set or `random.min_mask_fraction` is above 0. Before,
  it sampled inside the masks whenever the run had some, an image with an empty mask gave no patches, and a run with two
  mask types was refused. A run that has masks and names none now says so. To get the earlier patches back, set
  `common.matching.mask_type`. Runs without masks, and runs that set either setting, give the same patches as before.
- **`--set` takes strict TOML: text needs its quotes.** `--set common.mode=grid` no longer works; write
  `--set 'common.mode="grid"'`, as the refusal shows. A key set twice, or whole and in part, is refused, and so are
  values that no settings file can hold (a date, `nan`, `inf`).
- The old scope word `image` is refused: write `fov`.
- A setting you leave out is recorded with the source `brick_default` (before: `given`). `check` lists these defaults,
  `settings_used.toml` marks them `# default`, and a sub-table given in part, such as `[common.normalization]`, is
  recorded with the keys you gave. Values do not change.
- NumPy 2.0 or newer is needed (before, no minimum was stated). Python 3.11 to 3.14 is supported.
- Faster, with the same patches: finding the objects of cell masks, normalization with `scope = "patch"` on images with many
  cells, and resizing patches of several channels. A run folder is opened and checked once per run.
- The installers use LabConstrictor template 0.1.48: the launcher opens without the tabs of earlier sessions, and
  the Windows uninstaller stops the running app first.

### Fixed

- **In cell mode, `extraction.pad_mode = "constant"` now fills a patch at the image edge to its full `patch_size`** with
  `constant_values`; before, it had no effect there. This changes the array size, the `output_*` and `pad_*` columns and,
  with `output_size`, the pixels of such patches. Runs with `"clip"` (the default) are unchanged. A `constant_values`
  that the image type cannot hold (on `uint16`: `-1`, `70000`, `0.5`, NaN) is refused; before, it was changed silently.
- A refused preprocessing run keeps preprocessing's own code and message, for example `masks_folder_not_found`;
  before, most became `preprocessing_run_refused`, with the advice to run preprocessing again.
- `--set` with an earlier output folder is refused as `ENTRY_SETTING_INVALID`, with what to do.
- Clearer messages: a refusal about masks names the settings to set (`common.matching.mask_type`, `entry.mask_id`), and an unchecked
  mask says what to do when the masks folder was moved without the experiment.
- Notebook: "Sample only inside the masks" without a mask to use is refused; before, the box was ignored and
  the patches came from the whole image.
- Windows: the command line no longer reports a failure when its output goes to a file that cannot hold a folder's name.
- Documentation: `constant_values` is rounded to the precision of a float image; how to read the CSV files so that a
  name such as `01` stays text; a run with several mask types needs `common.matching.mask_type`.

### Removed

- **Breaking:** the public functions `axes_dict`, `move_axes`, `mapping_to_axes` and `resize_patches` (call `resize_patch` for
  each patch), `PlaneStatistics.records_for_image` (filter `records` by `source_relative_path`), `PatchRegion.has_z` (test
  `z0 is not None`) and `ConditionRepeatFolder.mask_folder`, which was always None (`technical_repeat` is now its fourth
  field).
- The keys of `[cell]` of v0.11.0 and earlier (`keep_border_objects`, `mask_id`, `object_set`, `binary_mask_policy`)
  are refused like any unknown name, also in an earlier output folder given as settings: write a settings file with
  `cellpatcher settings -o FILE` and run again. `cellpatcher.settings.MovedSettingsError`,
  `cellpatcher.entry.refuse_moved_changes` and the module `cellpatcher.moved_settings` are gone.
- Unused names outside the package's public list: the module `cellpatcher.consumer_guard`, `extract.extract_patches`,
  `run_reading.run_mask_layout`, `run_open.recorded_image_type` (use `run_image_type`),
  `masking.apply_label_masks_to_patches` (use `apply_label_mask_to_patch`) and `patch_sets.SEED_SCOPES`.

## [0.12.0] - 2026-12-21 - Settings: the border in [common], the choice of objects in [entry] (Spec ADR 0013)

### Changed: pin set P re-pinned to preprocessing v0.11.3 and normalization v0.12.1 (WAVE1)
- `setup.py` (core dependency and the `zarr` extra) pins morphobricks-preprocessing to the v0.11.3 commit `79c1ea6` (was the v0.11.0 commit `574f4ab`) and morphobricks-normalization to the v0.12.1 commit `5587318` (was the v0.12.0 commit `b861476`); `tests/test_dependency_pins.py`, `AGENTS.md` and the install docs follow. No code change. `RunInputs.check_consumer` is now available to the consumer guard; this change does not use it.

**Breaking: settings files of v0.11.0 and earlier must be changed once.** Every MorphoBricks brick
now keeps how a run on a folder picks its objects in one section, `[entry]`, and the border choice in
`[common]`.

### Added: CellPatcher's consumer manifest and its own guard (Z-stack plan step Z6; Spec ADR 0009)
- CellPatcher ships `morphobricks_consumer.toml` (package data, entry point group `morphobricks.consumers`), so
  that preprocessing refuses early, by name, a run CellPatcher cannot take when a user names it as the consumer
  (`describe --consumer cellpatcher`, and the run's re-check). It declares `volume_support = "none"`,
  `mixed_volume_support = false` and `requires_calibration = []` (CellPatcher patches 2-D plane images only);
  channels, RGB units and time-lapses are allowed.
- Every route that opens a run (`open_run`, hence `patch_run`, `validate_image_and_mask_folders`,
  `load_plane_statistics`, the notebook and the object scan; `run_folder`, `config_for` and `cellpatcher check|run`)
  now checks the whole run against the same file first, before settings, reuse or any read, whatever the run's
  `consumer_check` says (`consumer_guard.check_run`). A run with a Z-stack is refused with
  `R_CONSUMER_DIMENSIONS_NOT_ALLOWED`, naming every offending image.
- Nothing changes for plane runs: the pinned preprocessing still refuses Z-stacks, so no run holds one yet.

### Changed
- `cell.keep_border_objects` is now `common.keep_border_objects`.
- `cell.mask_id`, `cell.object_set` and `cell.binary_mask_policy` are now `entry.mask_id`,
  `entry.object_set` and `entry.binary_mask_policy`. They are still used in cell mode only.
- The names, values and meaning are unchanged; the other keys of `[cell]` stay.
- The output's record (`morphobricks_entry.json`) and `settings_used.toml` use the new names.

### How to update a settings file
- Move each line to its new section, for example `keep_border_objects = true` from `[cell]` to
  `[common]`, and `mask_id = "Cells"` from `[cell]` to a new `[entry]` section.
- Or write a new file with `cellpatcher settings -o FILE` and copy your values over.
- An old file, mapping or `--set` is refused (`ENTRY_SETTING_INVALID`), one line per key, naming
  the line to move (with `--set`, the `--set` to write instead). Nothing is read in part.
- An earlier output folder given as `--settings` still works: its recorded settings are read under
  the new names.
- The `CellPatcherConfig` fields (`CellConfig.exclude_border`, `CellConfig.binary_mask_policy`,
  `MatchConfig.mask_id`, `CommonConfig.object_set`) did not change.

## [0.11.0] - 2026-12-09

### Changed
- Version updated from 0.10.0 to 0.11.0

**Commit Details:**
- Hash: [`d2fb9d48`](https://github.com/CellMigrationLab/CellPatcher/commit/d2fb9d48675bf7ae33dc4526c2714b0a7b7393f4)
- Author: guijacquemet
- Date: 2026-12-09 23:04:32 +0200
- Message: Merge pull request #169 from CellMigrationLab/claude/release-version

Release version bump: CellPatcher 0.11.0

---
## [0.11.0] - 2026-12-10 - One route for the notebook, the command line and Python

**A major, breaking release.** The notebook, `cellpatcher run` and `cellpatcher.run_folder` now run
the same steps with the same defaults: the notebook's export is `run_folder`, and the same settings
give the same files.

### Filters
- **Changed:** `foreground_threshold = "otsu"` is the preprocessing brick's Otsu
  (`image_qc.histogram_metrics` on the normalization brick's histogram; Spec ADR 0014 S8), not
  scikit-image's, which CellPatcher never declared (the setting failed without it).
  - Integer images up to 16 bits: the threshold and the foreground fraction are unchanged
    (identical to the earlier scikit-image result), but for the exact ties below.
  - Floats: the threshold is the midpoint of one of 10,000 histogram bins; scikit-image's is the
    centre of one of 256. On a two-cluster `float64` image (0.2 and 0.8) the thresholds are 0.259988
    and 0.2595313 (a difference of 4.6e-4, 0.06% of the 0.72 range), and the foreground fractions
    0.501 and 0.502, so a patch set filtered with `otsu` can change at the boundary.
  - Integers wider than 16 bits: when the value range exceeds 65,536 values, the threshold is the
    midpoint of one of 65,536 bins, not a value (119999.5 against scikit-image's 120000 on a range
    of 240,000 values). When the range fits the bins, the threshold is identical.
  - Exact ties between two splits (the same between-class variance as exact fractions) can resolve
    differently, since the two round differently in float64: 3 of 3,000 random small `int16` images
    differ, all exact ties (for example levels 3, 7, 11 with counts 3, 4, 3: 3 against 7).
  - The comparison is `tests/test_otsu_against_skimage.py`, which pins each difference.
  - NaN and inf pixels are ignored for the threshold (scikit-image raised on them).
  - `bool` images are cast to `uint8` and `float16` images to `float32`, both lossless, before the
    threshold (the histogram does not take those types).

### Command line
- **Fixed:** a settings file or `--set` change that is not a setting is now refused with
  `ENTRY_SETTING_INVALID`, as `run_folder` refuses it; the command line printed the same message with
  no code (`"code": null`). Found by the Spec's ADR 0014 route-refusal check (G10).

### ADR 0014 gates
- The Spec's shared gates (ADR 0014 S9) are vendored in `tools/gates/`, pinned in `tools/gates.PIN`
  (checked by `tests/test_gates_pin.py`), and run by `tools/check.py` and CI against
  `tools/gates_baseline.json` (32 existing findings, to shrink) with the register
  `tools/gates_register.toml`. The shared `code_rules.py` comes with them; the brick's own copy and
  its SHA-256 test are gone. `tests/test_route_equivalence.py` checks the routes' refusals.

### Upgrading
1. **Make a new settings file** with `cellpatcher settings -o cellpatcher.toml [--mode MODE]` and copy
   your values over. Settings files of v0.10.0 (its template and `settings_used.toml`) and v0.10.0
   outputs given as `--settings` are refused. Old config JSON files and `run_config.json` still load
   with `load_settings`.
2. **The cell-only settings moved to `[cell]`:** `cell.object_set`, `cell.mask_id`, `cell.apply_mask`
   and `cell.mask_fill_value` (before: `common.object_set`, `common.matching.mask_id`,
   `common.extraction.apply_mask`/`mask_fill_value`), and the border choice is
   `cell.keep_border_objects` (default false).
3. **The patch mode is `common.mode`**; a top-level `mode` is refused.
4. **Removed functions and what to use instead:** `run_patching_pipeline` and
   `run_patching_condition_repeat_tree` → `run_folder(run_folder, settings=...)` (or `cellpatcher
   run`); `save_default_config`, `save_config_for_mode`, `load_config`, `apply_overrides`,
   `default_config` and `overrides=` → `load_settings`, `update_settings` and `save_settings`
   (`cellpatcher settings -o` and `--set` on the command line).

### Notebook
- **Breaking:** the export is `cellpatcher.run_folder`, the command line's route (Spec ADR 0007). The
  default output folder is `<preprocessing output>__cellpatcher` (before: `<experiment>_CellPatcher`),
  and the output also holds `settings_used.toml` and the record `morphobricks_entry.json`. A folder
  holding an output of the same settings is reused; any other existing folder is refused, never
  written into (before: written into). `notebook_session.export_patches_of_run` returns the entry's
  `EntryResult` (before: the tree run's list of leaves); its `output_dir` may be left out.
- **Breaking:** the cell patch size *Auto* is the command line's `"auto"`: one size fitted to the run's
  largest kept object (Spec ADR 0012 FP3), recorded as `cell.patch_size_fitted` and in
  `run_config.json`'s `patch_size_fit`. Before, *Per object* sized each patch to its own object; that
  choice and *Largest object of the dataset* (the same as *Auto*) are removed. Fixed sizes and the
  dataset's median, 90th and 95th percentiles (from the object scan) stay.
- **Breaking:** a run with several mask types needs `common.matching.mask_type`, and is refused
  without it, as in Python and on the command line (before: the first type was chosen silently).
- The preview, the object scan and *Show parameters per group* patch with the config the export runs
  (`entry.config_for`). The form starts at `defaults.toml`'s values.
- Removed: `notebook_session.file_run_config` (now `run_config`, the entry's config) and
  `refuse_output_inside_inputs` (the entry's `ENTRY_OUTPUT_PLACE`).

### One settings file for every route
Every route loads the settings, changes what it needs and patches a registered (preprocessed) run
folder: `run_folder` in Python, `cellpatcher run` and the notebook are the same call, and a brick
using CellPatcher does the same.
- **Breaking:** one settings file (TOML) holds every setting: `settings_version`, `[common]` with
  the patch mode `common.mode` (`cell`, `grid`, `random` or `whole_fov`; default `cell`) and its
  sub-tables, and all four mode sections. The mode is a declared setting, so the vendored settings
  module reads, merges and writes the whole file (`save_settings` is its save; only the commented
  template of `cellpatcher settings -o` is CellPatcher's own text). `load_settings(path_or_mapping=None,
  mode=None)` merges what is given onto `defaults.toml` (None: every default); a file without
  `common.mode` holding one mode section takes that mode. A top-level `mode` is refused, naming
  `common.mode`. `default_settings`, `load_settings`, `update_settings` and `save_settings` are exported from
  `cellpatcher`.
- **Breaking:** facts of the run are not settings and are refused in a settings file, naming why:
  `common.image_axes`, `mask_axes`, `output_dir`, `extract_arrays`, `preprocessing_run`,
  `condition`, `biological_repeat`, `technical_repeat`, `common.export.enabled` and
  `common.normalization.plane_histograms`/`manifest`/`experiment_root`/`masks_root`
  (`settings.NOT_SETTINGS`). Old config JSON files and every `run_config.json` stay readable.
- **Breaking:** `[common]` holds only what every mode uses and each mode section only what that mode
  uses, so `[common]` plus the mode's section is exactly one run's settings. The cell-only settings
  are written in `[cell]`: `cell.object_set`, `cell.mask_id`, `cell.apply_mask` and
  `cell.mask_fill_value` (before: `common.object_set`, `common.matching.mask_id`,
  `common.extraction.apply_mask`/`mask_fill_value`, now refused there naming `[cell]`). They reach
  the config (`CommonConfig.object_set`, `MatchConfig.mask_id`, `ExtractionConfig`, unchanged) in
  cell mode only. Old config JSON files and `run_config.json` are read with them moved.
- **Breaking:** `cell.exclude_border` is `cell.keep_border_objects` in the settings (default false:
  objects touching the border are left out, as before). `CellConfig.exclude_border` is unchanged.
- **Breaking, removed:** `save_default_config`, `save_config_for_mode`, `load_config`,
  `apply_overrides`, `default_config`, the `overrides` parameters, `entry.settings_for` (use
  `settings_from_config`), and `run_patching_pipeline`, `run_patching_condition_repeat_tree` and
  `ConditionRepeatResult`. One internal file run, `cellpatcher.orchestration.patch_run(experiment_root,
  config=, masks_root=, progress=)`, replaces both: it patches every leaf of the run and returns one
  `PatchingResult`; `run_folder` calls it. Its outputs are those `run_folder` wrote before (byte for
  byte on the Spec fixtures): one `patches.csv`, `images.csv`, `positions.csv` and `run_config.json`
  at the output root, each leaf's patch files in its own subfolder. The per-leaf tables of the former
  tree run (its default without `combine_metadata=True`) and the one-leaf refusal of
  `run_patching_pipeline` are gone.
- **Breaking, removed:** `list_supported_files` (and `cellpatcher.io.UNSUPPORTED_IMAGE_EXTENSIONS`):
  CellPatcher discovers no file, the preprocessing run lists its images. The tests that only
  re-checked preprocessing's folder rules (links, flat roots, wells in `single`, label images that do
  not fit, header axes, multi-series files, duplicate positions) are left to preprocessing; CellPatcher
  keeps the tests of its own behaviour and one test that a refusal of the run is passed on.
- **Breaking:** settings files of v0.10.0 (its template, `settings_used.toml`) and v0.10.0 outputs
  given as `--settings` are not read: write a new file with `cellpatcher settings -o FILE` and copy the
  values over (an earlier output is refused with `ENTRY_SETTING_INVALID`, naming `common.mode`).
- The notebook card refuses a `common.mode` other than its own, and `--set` refuses a key given both
  as a value and as a table (before: ignored, and an `AttributeError`).
- **Breaking, command line:** `cellpatcher settings -o FILE [--mode MODE]` writes every setting with
  its default and help (an existing file is never replaced); `cellpatcher run|check RUN [--settings
  FILE | earlier output] [--set KEY=VALUE ...]` changes settings by dotted path (`--set
  common.mode=grid --set grid.tile_size=128`; a value is TOML, or the bare text). `--set` with an earlier output is refused.
- **Added:** `run_patching(images, masks, *, settings=..., mode=...)` takes the same settings in
  memory (`config=` stays, for arrays other than YX; giving both is a `TypeError`), and
  `image_metadata` may set `condition`, `biological_repeat` and `technical_repeat` per image.
- `settings_used.toml` in an output is a settings file of this format: run it again with
  `--settings`.

### Python
- **Added:** `run_folder(..., progress=None)`, called as each output folder is patched; and
  `entry.config_for(run_folder, settings, ...)`, the config `run_folder` runs, nothing written.
- **Fixed:** `run_folder` and `cellpatcher run` refused every normalization at the `fov`, `plane` or
  `biological_repeat` scope (`normalization.experiment_root=...: leave it unset`). The entry now sets
  no normalization path: the file run reads the run's table and folders.
- Tests: `tests/test_routes_demo_image.py` patches the repository's demo image through every route
  (`orchestration.patch_run`, `run_folder`, `cellpatcher run`, the notebook, and `run_patching` in memory) in every
  patch mode and checks the patches are bit-identical.
- `CellConfig(patch_size="auto")` in memory (`run_patching`) is
  unchanged: each patch covers its own object. The run-folder route fits one size instead.
- Internal: patch finishing (crop, normalize, mask, resize) has one implementation,
  `delivery.finish_patch`, used by every delivery (eager arrays, exported files, `iter_patch_arrays`,
  `iter_run_patch_arrays` and the Torch datasets). The files are unchanged.
- Internal: one object rule (`object_geometry.kept_objects`, with `object_centroids`) for the cell
  strategy, the object scan and the crop-extent fit; the cell strategy takes boxes from
  `object_boxes` in one pass. One request to the resolver (`run_request.request_for`, `ask`,
  `raise_refusals`), used by file runs, the entry and the fit. No output changes.
- Internal (Spec ADR 0014 S1, S2): no module imports one of a higher layer. The `run_config.json`
  readers (`run_config_version`, `config_from_dict`, `delivery_config`) moved to `cellpatcher.config`,
  the row readers (`parameters_from_row`, `normalization_fields`) to `cellpatcher.patch_normalization`,
  `PreprocessingCheckError` to `cellpatcher.errors`; the old names still import. The default
  percentile is the normalization brick's `DEFAULT_PERCENTILE`, also for the notebook preview's
  contrast (`normalization_review.display_range`). No output changes.

## [0.10.0] - 2026-12-03 - The v0.10.0 wave: settings (Spec ADR 0011), plane histograms schema 6 (ADR 0008), run-level fits and patch sets (ADR 0012), the run-folder entry (ADR 0007)

Pins preprocessing `v0.10.0` and normalization `v0.10.0` (core and `zarr` extra); while the wave was
built, the commits of their wave branches (CellMigrationLab/morphobricks-preprocessing#612,
CellMigrationLab/morphobricks-normalization#125).

### Plane histograms schema 6 (Spec ADR 0008)
- Dependencies: `morphobricks-normalization` and `morphobricks-preprocessing` (core and `zarr` extra) are
  pinned at their `v0.10.0` tags, and `pyarrow>=18` is declared (PQ8, no upper
  bound). The run's histogram table is `plane_histograms.parquet` (schema 6), read through `RunInputs`; a
  run written with schema 5 is refused by preprocessing (`RUN_FOLDER_VERSION`, with the fix: run
  preprocessing again; nothing is converted).
- **Breaking:** provenance records the table's **content digest** (`content_sha256`, PQ6), its identity
  across `pyarrow` versions, not the file's SHA-256 (preprocessing's run manifest version 6 has no
  `csv_sha256`). `PlaneStatistics.csv_sha256` is renamed `content_sha256`; `run_config.json`'s
  `normalization_inputs` records `plane_histograms_content_sha256` in place of `plane_histograms_sha256`,
  and its `schema_version` and `manifest_version` are `"6"`.
- **Breaking:** `run_config.json`'s `normalization_settings` is the brick's settings with every key,
  `NormalizationSettings.to_settings()["common"]` (normalization v0.10.0 removed `to_dict`), as
  preprocessing's `ScalingFit.record()` holds them; before, `to_dict()` (only the keys that apply, and
  `library_version`). Records written before stay readable.
- A table normalization refuses is caught as `PlaneHistogramsError` (no longer its `CsvFormatError`
  alias); messages, docs and the notebook name `plane_histograms.parquet`.

### Run-level fits and patch sets (Spec ADR 0012)
- **Added:** the run-level crop extent, moved from MorphoFeature (FP3): `max_object_extent(planes,
  object_set, *, refusal=None)` over planes the caller reads, `fit_max_object_extent(inputs, object_sets,
  *, fovs=None, binary_mask_policy=None)` over a run folder (masks read with `RunInputs.read_objects`),
  and `CropExtent` with `record()` (MorphoFeature's keys: `extent`, `plane`, `label_id`, `n_objects`,
  `n_planes`, `skipped`). An object set without an interior object is preprocessing's `FIT_NO_OBJECT`.
  Both take `keep_border_objects=False`, `min_area=None` and `max_area=None` (keyword-only): which
  objects count, for a caller that cuts the objects a cell run keeps (owner decision B1 Q14 of
  2 December 2026). The defaults are FP3's fit, unchanged for MorphoFeature and MorphoEmbed.
- **Added:** patch sets, moved from MorphoFeature (FP4): `PatchSet`, `PatchDescriptor`, `PatchPlane`,
  `PlaneRefusal`, `EmptyRegion`, `PatchSetError`, `cut_patch_set`, `cut_sets`, `object_mask_refusal`,
  `fit_patch_side` (a `cell` set's `side: fitted`), and `cut_run_patch_sets(inputs, sets, *, fovs=None)`,
  which cuts named sets on every plane of a run folder (`PlaneCut` per plane). Every descriptor, plane
  refusal and empty region equals MorphoFeature's before the move (ADR 0012 T5;
  `tests/fixtures/adr0012`), and every crop-extent record too (T4).
- A run's plane text is **MorphoFeature's `PlaneKey` text, exactly** (owner decision B1 Q10 of
  2 December 2026): the FOV key fields, then `t<t>` when the image has a `T` axis and `z<z>` when it
  has a `Z` axis, of any length, joined by `/` (`CTRL/rep1/single/img0`, `time/rep1/single/b/t2`, an
  OME-Zarr image with T and Z of one plane `.../a/t0/z0`). `cut_run_patch_sets` writes it in
  `PlaneCut.plane` and `fit_max_object_extent` in `CropExtent.plane`; the run planes' `PatchPlane.t` and
  `z` follow the same rule, so a descriptor's `t`, `z0` and `patch_id` are those MorphoFeature cuts on
  that plane. Pinned against a literal copy of MorphoFeature's format (`tests/test_patch_sets.py`).
- **Breaking** (for code that used `cut_run_patch_sets` or `fit_max_object_extent` from this wave
  branch before `610820b`): for an image with a `T` or `Z` axis of length 1 (an OME-Zarr image, for
  example), a run plane now has `t = 0` / `z = 0` where it had None, so its descriptors' `t` and `z0`
  are 0, its `patch_id`s gain `t0000/` and `z000/`, and its plane text (`PlaneCut.plane`,
  `CropExtent.plane`) ends `/t0/z0`. Before, `t`/`z` were named only for an axis of several planes.
  Images without the axis, and axes of several planes, are unchanged.
- **Breaking:** the repeat groups have one source, preprocessing's `RunInputs.repeat_groups()` (FP1):
  `cellpatcher.normalization.repeat_groups` is removed. Its refusals keep their codes
  (`missing_repeat_group`, `repeat_group_conflict`) and come as preprocessing's text, unchanged, with an
  empty action (the fix is in the message).
- **Breaking:** the border rule has one implementation, preprocessing's `border_labels` (FP9):
  `cellpatcher.border_labels` (and `cellpatcher.object_geometry.border_labels`) is **removed outright**,
  with no re-export and no deprecation alias (owner decision of 2 December 2026): import it from
  `morphobricks_preprocessing`. `object_boxes`
  checks a mask with preprocessing's `checked_labels`, and `object_sides`, the cell scan and the cell
  strategy call `border_labels` instead of testing the edge themselves; the same objects are left out.
- The group fit stays CellPatcher's route (normalization's `scope_groups` and `fit` per group), and
  `group_parameters` equals preprocessing's `fit_scaling` bit for bit for every method, scope and
  `per_time_point` (T2, `tests/test_scaling_fit_parity.py`). It is not yet replaced by `fit_scaling`,
  which has no `plane` scope and refuses a channel only some FOVs have (CellPatcher's
  `partial_channels="planes_with_channel"`).

### The entry on a validated run folder (Spec ADR 0007)
- **Added:** `cellpatcher.run_folder(run_folder, output=None, *, settings, experiment_root=None,
  masks_root=None, check=False) -> EntryResult`, and the `cellpatcher` command: `cellpatcher run
  RUN_FOLDER --settings FILE [--output DIR] [--set SECTION.KEY=VALUE]`, `cellpatcher check ...` and
  `cellpatcher settings -o FILE --mode MODE [--run-folder RUN_FOLDER]`. The run folder is the only path;
  the settings are ADR 0011's (one mode section names the mode); nothing the person did not pass reaches
  the run except the Spec default `cell.keep_border_objects = false`; the output is
  `<run folder>__cellpatcher` next to the run folder, with `settings_used.toml` and the record
  `morphobricks_entry.json` written last; a rerun with the same inputs reuses it, other inputs are
  refused, never overwritten. Refusals are preprocessing's, unchanged (`RUN_FOLDER_*`, `A_*`,
  `ENTRY_*`). The files are those of `run_patching_condition_repeat_tree` on the same folder, byte for
  byte. `cellpatcher.notebook_entry.entry_card(mode)` is the notebook card "Run on a validated folder".
- **`cell.patch_size = "auto"` in the entry** (owner decision B1 Q8 of 2 December 2026) means **one
  run-level fitted side**, unlike the in-memory `CellConfig(patch_size="auto")`, which sizes each patch to
  its own object (owner decision B1 Q13). The side is the run's crop extent, ADR 0012 FP3
  (`fit_max_object_extent` of the cell mode's object set over every FOV of the run folder), over the
  objects the run keeps (B1 Q14): objects touching the border count only with
  `cell.keep_border_objects = true`, and only objects within `cell.min_area` and `cell.max_area` count
  (no kept object: `FIT_NO_OBJECT`). It is fitted before the reuse check; every object gets that one
  side. The record keeps `cell.patch_size` = `"auto"` and, next to it, `cell.patch_size_fitted`
  (`value` the fitted side, `source` `fitted`, in the identity, and `fit` the fit's record with its
  `object_set`): a rerun with `"auto"` reuses, a changed fit is another output (`ENTRY_OUTPUT_EXISTS`
  naming `settings.cell.patch_size_fitted`). `run_config.json` has `cell.patch_size` = the fitted side
  (it loads back as the run that was cut) and `patch_size_fit` = `{"setting": "auto", ...the fit}`;
  `settings_used.toml` keeps `"auto"`. An integer works as before; any other text is
  `ENTRY_SETTING_INVALID`. `cellpatcher settings -o FILE --mode cell --run-folder RUN` writes
  `patch_size = "auto"` (it wrote a `<CHOOSE: ...>` placeholder). `check` fits it too (it reads the
  masks): the fitted side is in the identity.
- **Exit status 3** (ADR 0007, as fiberfeatures' and MorphoRelate's): `cellpatcher run` exits 3 when the
  output is written and some image failed, named by the record's `execution.failed_images`; a reused
  output is 0. The record holds `execution.failed_images` (`[]`, information, not identity).
  CellPatcher's route stops at the first image that fails, so such a run is refused (exit 1) and its
  output removed: a written output has no failed image, and 3 is not reached today.

**Settings contract (Spec ADR 0011) and normalization v0.9.0.**

CellPatcher follows the MorphoBricks settings contract accepted on 29 November 2026 (Spec ADR 0011,
migration table row 2): one way to load, modify, save and pass settings in every brick, and the
scope words every brick shares. No release before the whole ADR 0011 wave is in (owner decision).

### Added
- `cellpatcher.settings`: `default_settings(mode=None)`, `load_settings(path_or_mapping=None,
  mode=None)`, `update_settings(settings, changes)`, `save_settings(settings, path)` and
  `request_parameters(settings, mode)`, the names every brick shares, plus `config_from_settings(settings,
  mode)` and `settings_from_config(config)`. A settings file is TOML (JSON by its `.json` suffix),
  `settings_version = 1`; it may keep only what it changes, and an unknown section, key or nested key
  is refused, naming it. Every value is checked by the config dataclasses when settings are loaded,
  updated or saved.
- `src/cellpatcher/defaults.toml` (package data): every setting with its default, unit and help, the
  one source of the defaults, held equal to the config dataclasses by `tests/test_settings.py`.
  Sections: `common` (`CommonConfig`'s fields and the sub-tables `filters`, `export`, `extraction`,
  `matching`, `normalization`) and one per mode, `cell`, `grid`, `random`, `whole_fov`. The mode is the
  selector of `request_parameters`, never a key.
- `src/cellpatcher/_brick_settings.py` and `_brick_settings.PIN`: the Spec's settings module, vendored
  byte for byte from MorphoBricks-Spec `ce7c0c7` with `tools/vendor_settings.py` and pinned by its git
  blob ID (`tests/test_brick_settings_pin.py`). Standard library only: no new dependency.
- Normalization scope `plane` (one Z and T plane of an image, from `plane_histograms.csv`), from
  normalization v0.9.0.
- The installer ships the package data (`defaults.toml`, `_brick_settings.PIN`): CellPatcher's
  `bump_constructor.py` lists the files under `src/` besides the Python modules (a change to a template
  file, guarded by `test_the_installer_ships_the_package_data` and proposed upstream).

### Changed
- Dependencies: `morphobricks-normalization` moves from `v0.8.0` to `v0.9.0` (shared scope words,
  settings module). `morphobricks-preprocessing` stays at `v0.9.1`, which still pins normalization
  `v0.8.0`: **pip refuses to install the two together until preprocessing re-pins** normalization
  `v0.9.0` in the same ADR 0011 wave; `tests/test_dependency_pins.py` (owner decision D-h) fails until
  then.
- Normalization scope `image` is renamed `fov` (all Z and T planes of one image). `image` is read as
  `fov` forever, with a `DeprecationWarning`, wherever a scope is read (a setting, a settings or
  config file, `run_config.json`, a `patches.csv` row); it is never written: `patches.csv`'s
  `normalization_scope` and `run_config.json` record `fov`.
- The notebook's normalization scope list follows the shared words, with the default first.
- `run_config.json` is a run record, not a settings file: its format (version 2) is unchanged, and
  `normalization_settings` is still the normalization brick's `to_dict()` (deprecated there in v0.9.0).

### Deprecated
- `save_default_config`, `save_config_for_mode`, `load_config` and `apply_overrides` warn and will be
  **removed in v0.11.0**. Use `save_settings(default_settings(mode), path)`,
  `config_from_settings(load_settings(path), mode)` and
  `update_settings(settings_from_config(config), changes)`. `save_default_config` and
  `save_config_for_mode` now write settings files; `load_config` reads both kinds; `apply_overrides`
  (and the `overrides=` keyword of the run functions) merges with `update_settings`, so a bad value is
  refused at once instead of when the run starts.

### Breaking
- **The default normalization scope is now `biological_repeat`** (it was `image`), aligned with
  normalization v0.9.0. A config that enables normalization without naming a scope now pools each
  repeat group across conditions, and needs the preprocessing run's `plane_histograms.csv` (a run
  without it is refused before any image is read).
- `save_default_config` and `save_config_for_mode` no longer write the former config JSON
  (`run_config_version` 2 with a `mode`): they write ADR 0011 settings files.
- **Preprocessing's `RUN_FOLDER_*` refusals are passed on unchanged** (Spec ADR 0007 propagation rule and
  migration row J2; owner decision of 1 December 2026). When `RunInputs.open` refuses a run folder with a
  `RunFolderError`, the `PreprocessingCheckError` holds one issue whose `code` is the `RUN_FOLDER_*` code
  (`RUN_FOLDER_NOT_A_RUN`, `RUN_FOLDER_VERSION`, `RUN_FOLDER_STALE`, `RUN_FOLDER_MOVED`,
  `RUN_FOLDER_UNRECORDED`, `RUN_FOLDER_BUSY`, `RUN_FOLDER_LAYOUT`), whose `message` is the error's `str()`
  and whose `paths` are the error's, with an empty `action`. Before, these were `preprocessing_run_refused`
  (or `unrecorded_files` for files added since the run), with "The preprocessing run in ... cannot be
  used: " before preprocessing's text, the run folder (not the files) as the paths of
  `preprocessing_run_refused`, and CellPatcher's own suggested action. `unrecorded_files` is no longer
  raised. `preprocessing_run_refused` remains for a refusal without a `RUN_FOLDER_*` code (for example a
  manifest that cannot be parsed) and for a run whose `run_manifest.json` changed while CellPatcher read it.
  `RUN_FOLDER_STOPPED`, `RUN_FOLDER_REPORT_UNREADABLE` and `zarr_extra_missing` are unchanged. The notebook
  shows the code and preprocessing's message, with no "What to do".
- **`A_DESCRIPTION_REQUIRED` and `A_DRAFT_REFUSED` are passed on unchanged too** (ADR 0007's refusal table:
  "today's message, unchanged"; owner decision of 1 December 2026): the issue's message is preprocessing's
  `str()` (for example "No published experiment description (morphobricks.toml) was found in ...: every run
  needs one (A_DESCRIPTION_REQUIRED). Describe the experiment first: ..."), its path the run folder, its
  action empty. Before, `A_DESCRIPTION_REQUIRED` had CellPatcher's own message (preprocessing's in
  parentheses) and action, and `A_DRAFT_REFUSED` was reported as `preprocessing_run_refused`.
  `cellpatcher.run_open.DESCRIPTION_REQUIRED` is removed (use `DescriptionRequiredError.code` from
  `morphobricks_preprocessing`).

#### Migration
- For the behaviour of v0.9.1 and earlier, name the scope: `NormalizationConfig(scope="fov")`, or
  `scope = "fov"` under `[common.normalization]` in a settings file. Configs that already name a scope
  are unaffected, except that `"image"` is now read as `"fov"` (replace it to silence the warning).
- Replace `save_default_config(path)` with `save_settings(default_settings(), path)`,
  `save_config_for_mode(mode, path)` with `save_settings(default_settings(mode), path)`,
  `load_config(path)` with `config_from_settings(load_settings(path), mode)` and
  `apply_overrides(config, {"grid.tile_size": 64})` with
  `config_from_settings(update_settings(settings_from_config(config), {"grid": {"tile_size": 64}}), config.mode)`.
  Config JSON files written before stay readable by `load_settings`, forever.
- Readers of `patches.csv` that compare `normalization_scope` with a scope word should accept `image` as
  `fov` (rows written before v0.10.0 hold `image`).
- Code that checks a refusal's issue code: replace `"unrecorded_files"` with `"RUN_FOLDER_UNRECORDED"`, and
  `"preprocessing_run_refused"` with the `RUN_FOLDER_*` code of the case (`RUN_FOLDER_NOT_A_RUN`,
  `RUN_FOLDER_VERSION`, `RUN_FOLDER_STALE`, `RUN_FOLDER_MOVED`, `RUN_FOLDER_LAYOUT`, ...), or test
  `issue.code in morphobricks_preprocessing.RUN_FOLDER_CODES`. The refusal itself is the exception's
  `__cause__`, a `RunFolderError` with `code`, `paths` and `reason`. Do not match the message text: it is
  preprocessing's (Spec ADR 0007), not CellPatcher's. A refusal of an unconfirmed repeat that was checked as
  `preprocessing_run_refused` is now `A_DRAFT_REFUSED`; `A_DESCRIPTION_REQUIRED` keeps its code, and its
  fix is in the message (the issue's `action` is empty).

### Fixed
- Preprocessing's run-folder refusals (Spec ADR 0007, CellMigrationLab/morphobricks-preprocessing#604) are
  followed: `RunInputs.open` refuses a run folder with a `RunFolderError` carrying a `RUN_FOLDER_*` code, its
  paths, its reason and the ADR's text, which CellPatcher now passes on unchanged (see Breaking). A
  `discovery_report.json` of another report version is `RUN_FOLDER_VERSION` (ADR 0007 revision R3), no longer
  `RUN_FOLDER_REPORT_UNREADABLE`; an experiment whose images (or masks) are all missing where the run
  recorded them is `RUN_FOLDER_MOVED`. The tests check the code, paths and reason, not the wording, and pin
  no preprocessing version. The notebook's common problems and the docs name the codes.
- Exported patches are no longer delivered when their run config cannot be read (issue #141,
  consolidation item A1). `iter_exported_patches` and `ExportedPatchTorchDataset` now check the
  rows' `config_file` with `read_patch_table`'s check before any patch is delivered, and refuse
  (`PatchTableError`, a `ValueError`) a `run_config.json` that is named but missing, several config
  names, rows of which only some name one, a config that is not JSON, not a JSON object or not
  `run_config_version` 2, and rows holding `Normalization_` parameters with no `config_file`.
  Before, a named but missing config was read as "no normalization": files exported with
  `export_values="raw"` were returned as raw values where normalized ones were expected, with no
  error. `iter_exported_patches` now refuses when called rather than at the first patch, and
  `load_exported_patch` refuses a row naming a config file when no `run_config` is given.
  Values are unchanged for every table that was read correctly before (parity tests).
- The object set of a described run is its canonical mask ID (issue #145, consolidation item A9).
  In a folder or tree run in cell mode without `common.object_set`, the `object_set` column and
  the object-set level of `patch_id` are now the description's mask ID the run's resolver bound
  (`masks.<ID>`), as MorphoFeature and MorphoObjects key objects. Before, they were the mask's
  source type made into a name (characters other than letters, digits, `.`, `_`, `-` replaced by
  `_`): a mask `Cells` of source type `cell masks` gave `cell_masks`, and two masks whose types
  differed only in such characters (`cell masks`, `cell_masks`) gave one object set, so the same
  label in the two masks had one `patch_id`. A run that bound no mask ID is refused instead of
  named. **Identity change** (approved, owner decision of 2026-11-30): `object_set` and `patch_id` (and exported file names) change for
  every described run whose mask ID differs from its source type; they are unchanged where the
  ID equals the type (the ID the description proposes for a type that is already a valid ID).
  Patch pixels, normalization parameters, `images.csv` and `positions.csv` do not change; with
  patch-scope normalization `normalization_group` (the patch_id) changes with it. On the Spec
  fixtures v07/v08 the nine cell-mode cases of `tests/test_v062_output_parity.py` change only in
  these names; their digests were regenerated. Outputs or caches keyed by the old `object_set` or
  `patch_id` must not be reused with the new ones.
  In-memory runs keep `"mask"` when nothing names the object set (owner decision of 2026-11-30). `ids.object_set_from_mask_type`
  (internal, not exported) is removed.

---
## [0.9.1] - 2026-11-27

### Changed
- Version updated from 0.9.0 to 0.9.1

**Commit Details:**
- Hash: [`fa79a550`](https://github.com/CellMigrationLab/CellPatcher/commit/fa79a550047a9530929abf3c8c695b8d5c3f5d09)
- Author: guijacquemet
- Date: 2026-11-28 00:43:08 +0200
- Message: Merge pull request #138 from CellMigrationLab/claude/pin-preprocessing-0.9.1

Release v0.9.1: preprocessing v0.9.1 (pin only)

---
## [0.9.1] - 2026-11-27

### Changed
- Version updated from 0.9.0 to 0.9.1
- Dependencies: `morphobricks-preprocessing` moves from `v0.9.0` to `v0.9.1`, a patch release. Only the
  pin moves: `morphobricks-normalization` stays at `v0.8.0` (the tag preprocessing `v0.9.1` pins), and
  no CellPatcher code changes.
- What preprocessing `v0.9.1` changes for CellPatcher users: nothing in the run folder or in how
  CellPatcher reads it. The manifest, the CSV schema and the description are unchanged, and
  `RunInputs.open` (and so `read_plane`, `read_mask` and `read_objects`) keeps its signature,
  checks and results; it now only reports its progress to the preprocessing notebooks and can reuse
  a content SHA-256 within one notebook press. In preprocessing's own mask scan, `piece_counts`
  is faster with byte-identical results, and a mask plane with no pixels is now refused
  (`mask_without_pixels`) when a run is made; both affect the run you create with the preprocessing
  notebook, not what CellPatcher reads from it. The rest of the release (Cellpose weights on first
  use, Register the masks, folder reads on a button press) concerns the preprocessing notebooks only.

---
## [0.9.0] - 2026-11-26

### Changed
- Version updated from 0.8.1 to 0.9.0
- Dependencies: `morphobricks-normalization` moves from `v0.7.1` to `v0.8.0` (additive:
  `time_series` and an underflow fix), and `morphobricks-preprocessing` from `v0.8.0` to `v0.9.0`,
  the release that requires normalization `v0.8.0`.

---
## [0.8.1] - 2026-11-19

### Changed
- Version updated from 0.8.0 to 0.8.1

**Commit Details:**
- Hash: [`5722f70a`](https://github.com/CellMigrationLab/CellPatcher/commit/5722f70a41c8f022f4302c9528aa5005515b5ad4)
- Author: guijacquemet
- Date: 2026-11-19 23:54:14 +0200
- Message: Merge pull request #135 from CellMigrationLab/claude/release-0.8.1

Release v0.8.1: preprocessing v0.8.0 (pin only)

---
## [0.8.1] - 2026-11-19

### Changed
- Version updated from 0.8.0 to 0.8.1
- Dependencies: `morphobricks-preprocessing` moves from `v0.7.0` to `v0.8.0` (core dependency and
  the `zarr` extra); `morphobricks-normalization` stays at `v0.7.1`, the tag preprocessing `v0.8.0`
  pins. Pin-only release: no CellPatcher code change, and the run folders, `patches.csv` and
  `run_config.json` keep their formats (preprocessing `v0.8.0` has no format change). Which planes
  can be read changes through preprocessing (below).
- What preprocessing `v0.8.0` changes for CellPatcher users: `imagecodecs` becomes a required
  dependency and is installed with CellPatcher. CellPatcher reads every image through
  `RunInputs.read_plane`, which now checks the memory of reading all of a plane's channels before
  any pixel is read (preprocessing #344) and refuses with `PlaneMemoryError` over preprocessing's memory limit
  (default 1 GiB): the largest **compressed** plane accepted drops to about two thirds (RGB `uint8`
  deflate tiles), so a plane that read under v0.7.0 can now be refused; the largest
  **uncompressed** contiguous plane grows (RGB `uint8` about 146 to 170 MiB per channel). The
  bounded readers decode only TIFF codecs with a measured memory bound (uncompressed, deflate, LZMA,
  and now also LZW and 8-bit JPEG in the measured form, which v0.7.0 could not read this way); at
  any plane size, a TIFF stored with another codec or predictor
  (for example PackBits, Zstandard, WebP, JPEG 2000, the floating-point predictor) is refused from
  its header with `compression_not_bounded`, naming the fix (save it again uncompressed, deflate,
  LZW or LZMA, or as OME-Zarr). Nothing falls back to another decoder.
- Reason: the MorphoBricks bricks must all pin the same core tags (pip refuses two URLs for one package).

---
## [0.8.0] - 2026-11-17

### Changed
- Version updated from 0.7.1 to 0.8.0

**Commit Details:**
- Hash: [`fe559db0`](https://github.com/CellMigrationLab/CellPatcher/commit/fe559db0b9bdef96621e1a712ca70bc744009f58)
- Author: guijacquemet
- Date: 2026-11-17 15:47:45 +0200
- Message: Merge pull request #134 from CellMigrationLab/claude/release-0.8.0

Release v0.8.0: preprocessing v0.7.0, normalization v0.7.1; #126, #129/#131, #125, #124

---
## [0.7.0] - 2026-11-16

### Changed
- Version updated from 0.6.2 to 0.7.0

**Commit Details:**
- Hash: [`9d54597d`](https://github.com/CellMigrationLab/CellPatcher/commit/9d54597da5ff89bfa8d9b2724181e051d69e1138)
- Author: guijacquemet
- Date: 2026-11-16 14:28:03 +0200
- Message: Merge pull request #119 from CellMigrationLab/claude/release-0.7.0

Release v0.7.0: one policy for binary masks (ADR 0005 step 3), G1, BM8; preprocessing v0.6.0

---
## [0.6.2] - 2026-11-15

### Changed
- Version updated from 0.6.1 to 0.6.2

**Commit Details:**
- Hash: [`6f8c8710`](https://github.com/CellMigrationLab/CellPatcher/commit/6f8c87102a95b29d753e8d173ac61a2858b9ef2e)
- Author: guijacquemet
- Date: 2026-11-15 09:59:33 +0200
- Message: Merge pull request #116 from CellMigrationLab/claude/release-0.6.2

Release v0.6.2: WindowedMask; pins preprocessing v0.5.6 (patch)

---
## [0.6.0] - 2026-11-14

### Changed
- Version updated from 0.5.0 to 0.6.0

**Commit Details:**
- Hash: [`efa70622`](https://github.com/CellMigrationLab/CellPatcher/commit/efa7062297d0dfdf0518c5be23e8161234d77b70)
- Author: guijacquemet
- Date: 2026-11-14 10:18:12 +0200
- Message: Merge pull request #111 from CellMigrationLab/claude/release-0.6.0

Release v0.6.0: preprocessing v0.5.3, normalization v0.6.0

---
## [0.3.0] - 2026-11-10

### Changed
- Version updated from 0.2.0 to 0.3.0

**Commit Details:**
- Hash: [`d490fd22`](https://github.com/CellMigrationLab/CellPatcher/commit/d490fd2228b39f0d1bc60bb388e38468ff29853b)
- Author: guijacquemet
- Date: 2026-11-10 17:39:55 +0200
- Message: Merge pull request #98 from CellMigrationLab/claude/release-0.3.0

Release v0.3.0

---
## [0.2.0rc2] - 2026-11-03

### Changed
- Version updated from 0.2.0rc1 to 0.2.0rc2

**Commit Details:**
- Hash: [`af70da9c`](https://github.com/CellMigrationLab/CellPatcher/commit/af70da9c99f5019bc258045969610e52f05ac3e7)
- Author: guijacquemet
- Date: 2026-11-03 07:29:01 +0200
- Message: Merge pull request #75 from CellMigrationLab/claude/pin-preprocessing-rc4

Pin preprocessing v0.4.0rc4; prepare v0.2.0rc2

---
## [0.8.0] - 2026-11-17 - Preprocessing v0.7.0, normalization v0.7.1; a stopped run's refusal passed on (#126); TIFFs written as planes (#129, #131); channel IDs on every patch (#125); D47 documented (#124)

The v0.8.0 release (17 November 2026), from #127, #130, #132 and #133. A minor release because public API and
behaviour change: `write_array` to a TIFF without `axes` is refused (#131, **Breaking** below), `patches.csv` gains
the `channel_ids` column and `read_patch_table` refuses a table without it (#125), a stopped preprocessing run is
refused with preprocessing's own codes (`RUN_FOLDER_STOPPED`, `RUN_FOLDER_REPORT_UNREADABLE`) instead of
`preprocessing_run_refused` (#126), and the preprocessing pin moves to a new minor. It pins preprocessing `v0.7.0`
(`8865b72`; core and `zarr` extra; was `v0.6.1`) and normalization `v0.7.1` (`fcfaeac`; was `v0.7.0`), the tag
preprocessing `v0.7.0` pins (owner decision D-h). `__version__`, `setup.py` and every notebook (`RELEASE_TAG`,
`current_version`, `notebook_latest_versions.yaml`) are `0.8.0`. Pixels of every patch are unchanged; what changes
in the written files is listed under each **Changed** below. Bricks that pin CellPatcher pin `v0.8.0` together with
preprocessing `v0.7.0` and normalization `v0.7.1` (pip refuses two URLs for one package).

Reviewer's note on #126 (independent review of #133): for a folder that holds neither a `run_manifest.json` nor a
stopped run's report (no report, a `check` report or a provisional one), the refusal stays `preprocessing_run_refused`
but its suggested action now says to **give a written run or run preprocessing first** ("Give CellPatcher the output
folder of a preprocessing run that was written (it holds run_manifest.json), or run preprocessing on the experiment
first."); v0.7.1 said to run preprocessing again. A written run that is stale keeps the advice to run it again.

### Fixed (#126)
- **#126: a run preprocessing stopped on purpose is refused with preprocessing's own refusal, unchanged, and no
  advice of CellPatcher's.** On an output folder where preprocessing stopped without writing a run (Spec `v29`: RGB
  units beside fluorescence units, `R_HETEROGENEOUS_LAYOUT_NOT_ENABLED`), v0.7.1 refused with
  `preprocessing_run_refused` ("holds no run_manifest.json") and advised running preprocessing again, which stops
  the same way. Preprocessing v0.7.0's `RunInputs.open` raises `RunStoppedError` there; CellPatcher's
  `PreprocessingCheckError` (chained `from` it) now holds first an issue with its code `RUN_FOLDER_STOPPED` and
  its message, exactly, with an empty suggested action, then its `issues` (the stopped run's errors), unchanged and
  in order (Spec ADR 0005, construction and propagation: no rewording, no code of CellPatcher's around it). A run
  report preprocessing cannot read (`RunReportUnreadableError`) gives one issue with its code
  `RUN_FOLDER_REPORT_UNREADABLE` and message, naming the report. CellPatcher reads no `discovery_report.json`. A
  folder with neither a run nor a stopped run's report says to give a written run or run preprocessing first (no
  "again"); a written run that is stale (an image changed since, an older manifest) keeps the advice to run
  preprocessing again, which fixes it. `tests/test_stopped_run.py`. Reworked from draft PR #128.

### Documented (#124)
- **#124: decision D47 is kept and documented** (owner decision of 17 November 2026). In memory (`run_patching`,
  the object scan, `CellSegmentationStrategy`) an integer cell-mode mask is instance labels used as stored, so a
  0/1 integer region is one object, however many separate regions it has: an in-memory array carries no
  representation and its values cannot tell a region from labels, and CellPatcher labels no mask (Spec ADR 0005).
  `docs/plan.md` §13 records D47 with its reason; `docs/patching_modes.md` and `run_patching`'s docstring warn
  that a region passed to cell mode gives one large patch and to pass instance labels instead. No behaviour change;
  `tests/test_cell_strategy.py` pins it through `run_patching`.

### Changed (dependencies)
- **Dependencies:** pins preprocessing `v0.7.0` (`8865b72`; core and `zarr` extra; was `v0.6.1`) and
  normalization `v0.7.1` (`fcfaeac`; was `v0.7.0`), the tag preprocessing `v0.7.0` pins (owner decision D-h).
  Preprocessing v0.7.0 adds `RunStoppedError` and `RunReportUnreadableError` (#322), reports Spec `v29`
  (`R_HETEROGENEOUS_LAYOUT_NOT_ENABLED`) as the run's single refusal, caps an `unreadable_planes` message at 20
  planes per image (the report keeps them all) and words its coverage messages by the unit they count: the
  resolver's `A_SCOPE_INCOMPLETE` says "present in k of n images" (was "acquisitions"), the run's
  `partial_channel_coverage` warning says "imaging units". Normalization v0.7.1 writes a signed zero `-0.0` as
  `0.0` (its written text only; no API, schema or message change). No run format changes: runs of preprocessing
  v0.6.1 are read as they are.
- CellPatcher's code does not change for them. Four tests that quoted the resolver's old word now quote
  "images" (`test_cell_mask_request.py`, `test_channel_ids.py`, `test_condition_repeat_tree.py`,
  `test_ngff_labels.py`), and `docs/configuration_reference.md` quotes the new text. No golden changes: the parity
  golden `tests/fixtures/v062_parity/digests.json` and `tests/fixtures/shared_labeller/golden.json` pass unchanged
  (no golden case writes a `-0.0`).

*#131 follows #129/#130 (PR #132).*

### Fixed (#131)
- **#131: `cellpatcher.io.write_array` writes a TIFF with an explicit photometric, never tifffile's guess from its
  shape.** It called `tifffile.imwrite` without `photometric`, so an array with 3 or 4 along its first or last axis
  (`CYX` or `YXC` channels) was written as an RGB(A) image, with tifffile's `DeprecationWarning`. As for exported
  patches (#130), a TIFF is now written as planes (`photometric="minisblack"`, one page per Y/X image; one axis
  after X, as in `YXC`, is the samples of each page, `planarconfig="contig"`), and as RGB only when the caller
  declares it with `photometric="rgb"` for three channels as C just before Y and X (`CYX`, separate planes) or
  last (`YXC`, contiguous). The layout is chosen from the new keyword `axes` (one letter of `T`, `C`, `Z`, `Y`,
  `X` per dimension), never from the shape. Pixels, shape and dtype read back by `read_array` are byte-identical.
  `tests/test_write_array_tiff.py` (3 and 4 channels in `CYX` and `YXC`, `ZCYX`, RGB declared as `CYX`/`YXC`,
  the refusals, warnings as errors).

### Breaking: #131 (no backward compatibility, ADR 0002 AR10)
- **`write_array(path, array)` to a `.tif`/`.tiff` without `axes` is refused** (`ValueError` naming the fix:
  pass `axes=`, for example `axes="YX"`, and `photometric="rgb"` for an RGB image), as are axes that do not
  match the array, Y and X not last or followed by more than one axis, and `photometric="rgb"` on an array
  without three channels just before Y and X or last; nothing is written then. `.npy` and the other formats
  take no axes and are unchanged (`axes`/`photometric` are used for a TIFF only).

### Migration (#131)
- Pass the array's axes: `write_array(path, image, axes="YX")` for one image, `axes="CYX"`/`"YXC"` for channels,
  plus `photometric="rgb"` for an RGB image.

### Changed (#131)
- Every caller passes what it knows: the 70 TIFF `write_array` calls in `tests/` (all of 2-D images and masks)
  pass `axes="YX"`; no code under `src/`, `app/` or `notebooks/` calls it.
- `tools/code_rules_baseline.json` shrinks (the typed, documented `write_array`).

*#129 (PR #130) was found by the G4 adversarial suite (MorphoFeature draft PR #240, row A09) on `aca2c6c`.*

### Fixed (#129)
- **#129: a TIFF patch is written with an explicit photometric, never tifffile's guess from its shape.**
  `save_patch_array` called `tifffile.imwrite` without `photometric`, so a 3-channel fluorescence patch (`CYX`,
  DNA/ACTIN/PHASE) was written as an RGB image (axes `SYX`), a 4-channel one as RGBA, and any patch 3 or 4 pixels
  wide along its last axis as RGB; tifffile also warned (`DeprecationWarning`) that this default will change. A
  reader that trusts the TIFF tags took the channels for colour samples. Every patch is now written as planes
  (`photometric="minisblack"`), and as RGB only a patch of an `rgb` unit holding its three channels (`CYX` with
  separate planes, `YXC` contiguous), judged by the image type the run declares: a file run's `Fov.image_type`
  (the experiment description, through `RunInputs`), in memory `image_metadata["image_type"]` (`"channels"` or
  `"rgb"`, the description's values) or `normalization.image_type="rgb"`. An `rgb` patch with another number of
  channels or its C axis elsewhere is refused before any file is written; another `image_type` value, or one that
  contradicts `normalization.image_type`, is refused. The new non-column field `PatchRegion.image_type` carries it
  to the export (`patches.csv` is unchanged). `save_patch_array` takes `photometric`, `planarconfig` and
  `channel_ids` (keyword-only; the default writes planes), and `cellpatcher.export.tiff_layout` gives a patch's.
  `tests/test_tiff_photometric.py` (1 to 4 fluorescence channels, RGB `CYX`/`YXC`, the refusals, Spec v07 and v28
  file runs, no `DeprecationWarning`).
- **Review of #129: a planes patch with an axis after X (`YXC`, `ZYXC`) is one page per Y/X image.** tifffile pages
  an array by its last two axes, so a `YXC` fluorescence patch written as plain `minisblack` became Y pages of X by
  C strips; it is now written `planarconfig="contig"` (one Y/X page, the channels its samples), chosen from the
  patch's `output_axes`, never its shape. Pixels, shape and dtype read back are unchanged.

### Changed (#129)
- **Outputs:** a TIFF patch records its `channel_ids` (its C order) in its JSON image description as
  `"channel_ids"`, beside the `"shape"` tifffile already wrote there (`TiffFile.shaped_metadata`); a patch without
  channel IDs has none. A patch of 3 or 4 channels that is not of an `rgb` unit, and a patch 3 or 4 pixels wide
  along its last axis, change from one RGB(A) page to one page per plane: photometric, samples per pixel, planar
  configuration and page count change with it, not the pixels. Every other TIFF patch (1 or 2 channels, `rgb`
  units) changes in its image description only. Pixels, shape and dtype read back by `read_array`,
  `iter_exported_patches` and `ExportedPatchTorchDataset` are byte-identical; `patches.csv`, `images.csv`,
  `positions.csv` and `.npy` patches are unchanged. The parity golden `tests/fixtures/v062_parity/digests.json`
  is unchanged (it digests pixels, dtype and shape, and its cases have 2-channel patches only). Compared with
  `aca2c6c` on its 25 cases (736 TIFF patches) plus Spec v28 grid, whole-FOV and random runs (192 RGB patches,
  which `aca2c6c` wrote as RGB by the guess): every CSV identical, every pixel identical, and the image description
  the only tag that changed.
- `tests/test_patch_geometry.py` expects `image_type` as the last `PatchRegion` field; `tests/test_position_table.py`'s
  stand-in `Fov` has an `image_type`. `tools/code_rules_baseline.json` shrinks (the typed `save_patch_array`).

*#125 (PR #127) was found by the S3.4 adversarial suite (MorphoFeature draft PR #240, gate G3).*

### Fixed (#125)
- **#125: every patch of a described run records its channel IDs, in its C order.** Without normalization and
  without channel splitting, v0.7.1 recorded no channel ID at all (`c`, `channel_id` and `normalization_channels`
  empty, on the patch and in `patches.csv`), so the patches of two units storing DNA, ACTIN and ACTIN, DNA could
  only be told apart by assuming the channel order. The new field `PatchRegion.channel_ids` (column `channel_ids`,
  `;`-separated, after `channel_id`) holds the ID of every channel plane the patch holds, in its C order, from the
  run's description (`Fov.channel_ids`, the order the resolver's selections index): every ID of the image for a
  patch of every channel, `(channel_id,)` for a split-channel patch, the one ID of an image without a C axis. It is
  filled whatever the normalization and splitting settings, and equals `normalization_channels` when normalizing.
  In memory it comes from `image_metadata["channel_ids"]` by the same rules, and stays `None` for an image without
  them (as documented, nothing is taken by position), and for a plane without C axis and without
  `image_metadata["c"]` given the IDs of several channels. No existing field was used: `channel_id` names the one
  channel of a patch with `c`, and `normalization_channels` is documented as empty without normalization and is
  written only with the parameter columns. `tests/test_patch_channel_ids.py` (Spec v04 with the G4 suite's pixels:
  a plane depends on the image and the channel ID, never the C index, so the IDs are checked against the pixels).
  In memory, an image with several channels along C given `image_metadata["channel_ids"]` and `image_metadata["c"]`
  (without splitting) is refused: its patches hold every channel, so `c` would have labelled them with one ID
  (review of #127).

### Changed (#125)
- **Outputs:** `patches.csv` has one new last field column, `channel_ids` (before the dynamic `mask_fraction_*`
  columns); every other column, value, patch file, `images.csv` and `positions.csv` is unchanged. The parity golden
  `tests/fixtures/v062_parity/digests.json` changes in its 57 `patches.csv` digests only, one per table of every
  case: each new table with its `channel_ids` column removed has the v0.6.2 digest again (`DNA;ACTIN` in every row,
  the C order of Spec fixtures v07, v08 and v13; the grid tables there have no rows, so only their header changed).
  `tests/test_patch_geometry.py` expects the column after `channel_id`.
- **Reading:** `read_patch_table` (and `ExportedPatchTorchDataset`, which checks the same columns) refuses a table
  without the `channel_ids` column, like any table missing a column CellPatcher writes (nothing is defaulted): a
  table written by v0.7.1 or earlier must be written again by running CellPatcher again. A `channel_ids` cell is
  read as a tuple and checked with the normalization brick's `check_channel_ids`.

## [0.7.1] - 2026-11-16 - Fixes from the external audit of v0.7.0 (CP1, CP2, CP3, F3, F4); preprocessing v0.6.1

The v0.7.1 patch release (16 November 2026), from #121 and its review #123: fixes for the defects an external audit
of the tagged v0.7.0 (`9d54597`) found. It pins preprocessing `v0.6.1` (core and `zarr` extra; was `v0.6.0`: the
patch that records the verified mask fingerprint, also from the external audit) and normalization `v0.7.0`, the tag
preprocessing `v0.6.1` pins (owner decision D-h). `__version__`, `setup.py` and
every notebook (`RELEASE_TAG`, `current_version`, `notebook_latest_versions.yaml`) are `0.7.1`. Outputs on valid
inputs are byte-identical to v0.7.0's (`tests/test_v062_output_parity.py`, `tests/test_patch_identity.py`).
Behaviour changes only where v0.7.0 was wrong: a mask-free file run of a resolver of another contract version, an
in-memory multichannel image, or one plane of one, not named by channel ID or C index at a CSV scope, and an empty
sampling mask at `min_mask_fraction=0` (see below), each now refused or given no patch as the Spec says.

### Fixed
- **CP1: the resolver's contract version is checked for every described file run** (Spec ADR 0005 BM10).
  v0.7.0 returned before `RunInputs.resolve_request` when a run named no channel ID (`extraction.split_channels`),
  object set or sampling mask, so grid, whole-FOV and mask-free random runs read pixels from a resolver of any
  contract version. Such a run now asks the resolver with an empty `Request` (preprocessing v0.6.0 gives the
  version only in `ResolvedRequest.provenance.resolver_version`; an empty request is allowed and selects
  nothing) and is refused with `RESOLVER_VERSION_UNSUPPORTED` before any pixel read or output.
  `tests/test_cell_mask_request.py` (`test_cp1_*`).
- **CP2: at a CSV normalization scope a multichannel image is never matched to its rows by position.** Each
  channel plane finds its `plane_histograms.csv` row by the image's path and C index, and its channel ID was
  compared with the row's only when `image_metadata["channel_ids"]` was given: an in-memory image without IDs had
  its channels associated with the rows by position, so two channels with the same minimum, maximum and pixel
  count (all the plane checks compare) given in another order took each other's parameters. Such an image of more
  than one channel is now refused before any fit, `channel_ids_required` (a `PreprocessingCheckError` naming the
  image and the fix: pass its channel IDs in its C order, or use `scope="patch"`). A single channel needs no ID;
  a given one is still compared (`channel_id_mismatch`). File runs pass `Fov.channel_ids` and are unchanged.
  `tests/test_channel_id_normalization.py` (`test_cp2_*`). One channel plane of a multichannel image is refused the
  same way unless `image_metadata["c"]` names its C index: without it the plane was read as C0 (a 2-D plane with no
  `c`, or a C axis of one channel, whose index is its place in the array) and took C0's parameters (review of CP2).
  So is a 2-D plane given the `channel_ids` of every channel of its image but no `c`: it was named by the first ID,
  C0's, so its ID matched row C0's.
- **CP3: an empty region gives no patch at `min_mask_fraction=0` too** (owner decision of 16 November 2026:
  Spec ADR 0005 BM8 wins over the zero-fraction rule of F8). v0.7.0 applied the zero-fraction "no overlap filter"
  rule before looking at the region, so an all-zero random-mode sampling mask at an explicit `0` sampled the whole
  image. The validated region's emptiness is now checked first: an empty region gives no patch, status
  `no_patches` and reason `empty_region` in `images.csv` and `positions.csv`, at `None`, `0` and `> 0`, in memory
  and in file runs, with no "excludes no rectangle" warning. `0` keeps its meaning, no overlap filter, for a
  non-empty region only (unchanged). **Behaviour change, tests changed:** `tests/test_empty_region.py`'s
  `test_random_mode_at_fraction_zero_samples_an_empty_mask_as_no_mask` (which asserted the old behaviour) is
  replaced by `test_random_mode_at_fraction_zero_gives_an_empty_mask_no_patch_and_samples_a_non_empty_one_as_no_mask`;
  the strategy, in-memory and file-run tests there now run at `None`, `0` and `> 0`;
  `test_file_runs_of_the_other_modes_are_unchanged_by_an_empty_mask` keeps grid and whole_fov only; and
  `tests/test_random_masks.py` no longer expects an empty mask at `0` to give the unmasked rectangles
  (`test_an_empty_mask_at_fraction_zero_is_not_exhausted` now expects no region).
- **F3: missing conversion provenance is refused, never written as `[]`.** `run_config.json` of a file run wrote
  `recalled_conversions(...) or ()`, so a run whose resolver record of `mask_conversions` was not kept in the call
  recorded `"mask_conversions": []`, as if the resolver had recorded no conversion. It is now a `RuntimeError`
  before `run_config.json` (or any patch file of that output) is written; only the resolver's own empty record
  writes `[]`. `tests/test_cell_mask_request.py` (`test_f3_*`).

### Added
- **F4: a Windows test job.** `.github/workflows/cellpatcher_tests.yml` runs the `test`-extra suite on
  `windows-latest` (`pytest-windows`, Python 3.11) on every pull request: file-run mask paths, case-insensitive name
  collisions, reopening exported patches and interrupted publication are exercised on Windows. A failing test fails
  the job; none is skipped to get it green. `tests/test_ci_workflow.py` checks the job.

## [0.7.0] - 2026-11-16 - One policy for binary masks (Spec ADR 0005, step 3), images of different channel sets in one normalized run (G1), an empty region gives no patch (BM8); preprocessing v0.6.0, normalization v0.7.0

The v0.7.0 release (16 November 2026), from #117. A minor release because it removes public behaviour
(see **Breaking** below; as for v0.6.0, Spec ADR 0002 AR10: removed settings are refused, not converted).
It pins preprocessing `v0.6.0` (core and `zarr` extra; was `v0.5.6`) and normalization `v0.7.0` (was
`v0.6.1`), the tag preprocessing `v0.6.0` pins (owner decision D-h). `__version__`, `setup.py` and every
notebook (`RELEASE_TAG`, `current_version`, `notebook_latest_versions.yaml`) are `0.7.0`. Outputs on
instance masks are byte-identical to v0.6.2's (`tests/test_v062_output_parity.py`, 907 files).

### Changed
- Pins normalization `v0.7.0` (was `v0.6.1`), which adds `regions.check_region` and
  `contracts.refuse_resolver_version`, and preprocessing `v0.6.0` (core and `zarr` extra; was `v0.5.6`):
  Spec ADR 0005 steps 2 and 2b (resolver contract version 3, `RunInputs.read_objects`; the conversion
  helpers `binary_to_instances` and `classes_to_binary`, PR #308). Normalization `v0.7.0` is the tag
  preprocessing v0.6.0 pins (D-h).
- A file run reads the cell-mode object set with preprocessing's `RunInputs.read_objects` (the one helper
  that applies a recorded conversion; Spec ADR 0005 BM2, BM6), plane by plane, and checks the resolver's
  contract version right after `resolve_request`: exactly `SUPPORTED_RESOLVER_VERSIONS = {3}`, otherwise
  `RESOLVER_VERSION_UNSUPPORTED` from normalization's `contracts.refuse_resolver_version`, before any read
  or output (BM10).
- `run_config.json` of a file run writes the resolver's `Provenance.mask_conversions` records as is, at the
  top level under `mask_conversions` (`[]` without a conversion), for example
  `[{"mask_id": "TumorRegion", "conversion": "connected_components", "connectivity": 8, "labeller":
  "morphobricks_preprocessing.RunInputs.read_objects"}]`, or `parent_labels_as_area` with null
  `connectivity` and `labeller` (BM2).
- The resolver's refusals reach the caller with their code and message unchanged (the issue's `message`);
  the setting behind them and what to do are the issue's suggested action. A policy on a mask that is not
  `binary` is the resolver's own `ValueError`, no longer reworded.
- Regions are checked by normalization's `regions.check_region` (BM3, BM7): random-mode sampling masks,
  `fraction_masks` and `WindowedMask` (whose declared `dtype` is checked when it is made, before any read).
- The notebook shows a file run's recorded conversions read-only (an HTML line under **Mask type**, after
  the preview or the export) and offers no binary-mask setting (BM13).
- Outputs on instance masks are unchanged: every patch file, `patches.csv`, `images.csv` and
  `positions.csv` of file runs in every mode on Spec fixtures `v07`, `v08` and `v13` equal CellPatcher
  v0.6.2's (`tests/test_v062_output_parity.py`, 907 files); so do the patches of `v08`'s `binary`
  `TumorRegion` with the policy (8-connected was v0.6.2's default).

### Added: images of different channel sets in one normalized run (roadmap G1)
- A normalized run patches images with different numbers or orders of channels (Spec fixtures `v05`,
  `v06`, `v17`); the refusal "The images of this run have different numbers of channels" (Spec Stage 3,
  gate G3) is gone. Channels are matched by ID, never by position, and never padded or dropped;
  parameters are pooled and applied per channel ID; patch columns and `normalization_channels` keep each
  image's own C order.
- `NormalizationConfig.partial_channels`: `"refuse"` (default) keeps a channel only some planes of a fitted
  group have refused (`A_SCOPE_INCOMPLETE`, before any read in a file run); `"planes_with_channel"` is the
  normalization brick's explicit opt-in (the channel pooled over the planes that have it), recorded in
  `run_config.json` (`normalization.partial_channels` and `normalization_settings`).
- `tests/test_mixed_channel_counts.py`: on `v05`, `v06` and `v17` built as described runs with one
  intensity range per channel ID (a swap detector), every normalized patch value of a channel equals a fit
  over only the planes that have it, applied to that channel's own plane; the homogeneous runs `v07`,
  `v08`, `v13` keep v0.6.2's outputs (`tests/test_v062_output_parity.py`).

### Fixed: an empty region gives no patch, never a refusal (Spec ADR 0005 BM8, #118)
- Random mode with a sampling mask that has no non-zero pixel and `min_mask_fraction` unset or `> 0` gave
  `SamplingExhaustedError` and stopped the run. The image (plane) now has no patch and takes no draw; it is
  listed in `images.csv` with status `no_patches` and reason `empty_region` (`cellpatcher.types.EMPTY_REGION`),
  in `positions.csv` with `analysed_no_regions` and the same reason, and the other images of the run are
  patched as without it. In memory and in file runs; under a T split each plane is sampled alone.
- Unchanged: a non-empty mask too small or too sparse to give `n_patches` draws reaching the fraction is still
  `SamplingExhaustedError`; at an explicit `min_mask_fraction=0` an empty mask excludes nothing (F8); the fraction
  of a patch inside an empty `fraction_masks` region is `0.0` in every mode; an all-zero cell-mode object set has
  zero objects (reason "the patch mode generated no region in this image"); grid and whole_fov read no sampling
  mask. Outputs on non-empty regions are unchanged (`tests/test_v062_output_parity.py`).
- `tests/test_empty_region.py`: the strategy, every mode in memory, random file runs at `None`, `1/64`, `0.5`
  and `1.0`, a T split, normalization, and the refusal kept for a region too small for the patch.

### Breaking (no backward compatibility, ADR 0002 AR10)
- **Removed:** `cellpatcher.label_objects`, `BINARY_MASK_POLICIES`, `CONNECTIVITIES`,
  `BINARY_MASK_CONNECTIVITY` (BM6; the one labeller is preprocessing's `masks.binary.label_binary`);
  `cellpatcher.check_region_mask` (moves to normalization's `regions.check_region`);
  `cell.binary_mask_connectivity` (BM1: 8-connected, fixed) — a config or `run_config.json` naming it is
  refused as an unknown key (`TypeError` naming it), never mapped; `mask_policy.resolved_masks` and its
  context flag; `CellSegmentationStrategy.label_objects` (now `object_labels`, which labels nothing);
  `run_config.json`'s `cell.binary_mask_connectivity` and `preprocessing.mask_conversions` (replaced by the
  top-level `mask_conversions`; the old entry had a `role` key and no `connectivity`/`labeller`).
- **In memory nothing is converted** (BM4): a boolean (or float, or any non-integer) object set given to
  `run_patching`, `scan_cell_objects`/`scan_cell_patch_size` or `CellSegmentationStrategy` is
  `A_MASK_NOT_INSTANCES` with preprocessing's one message (`check_object_set`), and so is anything that is
  not a plain NumPy array (a list, None, a `numpy.ma.MaskedArray`, a memory map); `cell.binary_mask_policy`
  is refused there whatever the mask (it labelled a boolean mask before).
- **Float regions are `MASK_REGION_INVALID`** (reason `dtype`): float fraction masks (NaN-free ones were
  accepted, `!= 0`), float random-mode sampling masks (were `> 0` after `astype(bool)`) and a float
  `WindowedMask`. Lists, masked arrays, stacks and other shapes are `MASK_REGION_INVALID` with their reasons.
- The notebook checkbox "The mask is binary: label its connected components (8-connected)" is removed.
- The labels of a `binary` mask with the policy are 8-connected always: a former
  `binary_mask_connectivity=1` (4-connected) run cannot be repeated.

### Migration
- In memory: pass integer instance labels (for example `morphobricks_preprocessing.label_binary(mask)` of a
  boolean mask, the 8-connected components), with `cell.binary_mask_policy` None; or run the files as a
  described file run with the policy.
- A config file with `binary_mask_connectivity`: delete the key. `cell.binary_mask_policy` stays only as the
  file-run request field passed to the resolver.
- Threshold a probability map before using it as a fraction, sampling or windowed mask.
- Readers of `run_config.json` read the top-level `mask_conversions` (the resolver's records) instead of
  `cell.binary_mask_connectivity` and `preprocessing.mask_conversions`.
- Code matching the old reworded resolver messages (the "cell.binary_mask_policy=... converts a binary
  mask" prefix, the setting prefix of an issue) matches the code or the resolver's message instead.

---
## [0.6.2] - 2026-11-15 - `WindowedMask` (lazy windowed route); preprocessing v0.5.6

A patch release, additive only (owner decision of 15 November 2026: patch releases for lazy loading).

### Changed
- Pins preprocessing `v0.5.6` (core and `zarr` extra; was `v0.5.5`), which adds exact window reads
  (`read_window`, `read_mask_window`, `mask_window_plan`, `plane_shape`); normalization stays `v0.6.1`, the
  tag preprocessing v0.5.6 pins (D-h). CellPatcher's own behaviour does not change because of it.


An additive change: one new class and one new function; nothing that existed changes.

### Added
- `cellpatcher.WindowedMask(read, shape, dtype, memory_limit)` and
  `cellpatcher.windowed_foreground_counts(mask, rectangles)` (`mask_windows`, pure). A
  `fraction_masks` entry of `run_patching` may be a `WindowedMask` instead of an array: a reader
  `read((y0, y1, x0, x1)) -> ndarray` (half-open `pixel_edge` bounds, plane frame, as
  preprocessing's `RunInputs.read_mask_window`), the plane's `(height, width)`, the windows' pixel
  type and a memory limit in bytes. Each patch's foreground count is taken from disjoint blocks of
  the patches' bounding box, each read once and holding at most `memory_limit` bytes with its
  boolean foreground, so each pixel is read at most once per mask and the mask is never read whole.
  The fractions, the patches, their order and `patch_id` are bitwise those of the array path. A
  window of another shape or type, a floating window holding NaN or infinity, a `WindowedMask` of
  another shape than the image, a non-callable reader, a dtype that is not boolean, integer or
  floating, and a limit below one pixel are refused (`ValueError`). CellPatcher reads no file: the
  caller supplies the reader. For MorphoFeature's lazy windowed route, whose grid cut read its
  fraction masks whole. Tests (`tests/test_mask_windows.py`): binary, 0/1, instances,
  parent-label, floating and all-zero masks, across grid sides, overlaps, partial modes, plane
  edges and memory limits (and random, cell and whole-FOV patches), equal to the bit to the array
  path; a spy reader shows each pixel read at most once and every read under the limit.
  Documented in `docs/api_examples.md` ("Mask fractions from a mask read by windows").

---
## [0.6.1] - 2026-11-14 - `context_bounds` (Spec ADR 0004); preprocessing v0.5.5, normalization v0.6.1

An additive release: one new public function and its record; nothing that existed changes.

### Changed
- Pins preprocessing `v0.5.5` (core and `zarr` extra; was `v0.5.3`) and normalization `v0.6.1` (was
  `v0.6.0`), the tag preprocessing v0.5.5 pins (owner decision D-h). Preprocessing v0.5.4 added the
  RGB header override (Spec RH1) and mask-only requests on RGB units, and v0.5.5 is a pin release.
  Normalization v0.6.1 adds `stain.check_options`. CellPatcher's own code does not change for them;
  through the preprocessing resolver it calls, a request that names only masks on an RGB unit is now
  accepted (experiment-v1 section 8).

### Added
- `cellpatcher.context_bounds(bounds, margin, shape)` and its result `cellpatcher.WindowRecord`
  (`patch_checks`, pure geometry; MorphoBricks-Spec ADR 0004, decisions EW4 and EW5, accepted
  14 November 2026). For a patch `bounds = (y0, y1, x0, x1)` (half-open `pixel_edge`, plane frame), a
  margin `(my, mx)` in pixels and a plane of shape `(H, W)`, it returns the window record
  `context_bounds` (the patch grown by the margin, clipped at the plane edge), `origin`,
  `margin_requested` and `margin_clipped` (top, bottom, left, right) and `local_interior` (the patch in
  window-local coordinates). Non-integer values (floats, booleans) are a `TypeError`; a negative margin,
  a non-positive shape and bounds that are not a non-empty rectangle inside the plane are a
  `PatchBoundsError` (a `ValueError`). A `WindowRecord` built directly is checked the same way: each
  field must be a tuple of plain `int` (a list, a NumPy scalar or a boolean is a `TypeError`), and every
  field must equal what `context_bounds` gives for its patch (`origin + local_interior`), margin and
  plane (else `PatchBoundsError`). MorphoFeature's windowed execution will take its windows from
  here (it computes no geometry). The tests reproduce the Spec's reference cases
  (`tools/test_execution_frames.py` at Spec `b7b74f4`), give every field of partly clipped sides,
  the four corners, a whole-plane patch and a margin wider than the plane, and check random rectangles
  and margins against the exact formulas.
  Documented in `docs/api_examples.md` ("Patch geometry for other bricks"). No existing behaviour or
  output changes.

---
## [0.6.0] - 2026-11-14 - Channels by canonical ID only, transition code removed, partial channels refused before any read; preprocessing v0.5.3, normalization v0.6.0

The v0.6.0 release (14 November 2026; the version is the owner's proposal: it removes public
behaviour). It pins preprocessing `v0.5.3` (core and `zarr` extra; was `v0.5.2`) and normalization
`v0.6.0` (was `v0.5.0`), the tag preprocessing `v0.5.3` pins (owner decision D-h; pip refuses two
different direct URLs for one package). `__version__`, `setup.py` and every notebook (`RELEASE_TAG`,
`current_version`, `notebook_latest_versions.yaml`) are `0.6.0`. It carries #106 (installer pins),
#108 (issue #107), #109 and the compatibility sweep #110. Owner policy of 2026-11-10 (Spec ADR 0002 AR10): no backward compatibility for the removed behaviour
below; old settings are refused, not converted. Neither new pin changes a format: run manifest version
5, `plane_histograms.csv` schema version 5 and resolver contract version 2 are those of v0.5.0, so a
preprocessing v0.5.2 run is read as it is. The MorphoBricks-Spec test material stays at `69a58b3`
(preprocessing v0.5.3 vendors the same commit).

### Breaking: compatibility sweep (#110; CP-1..CP-15, Q-CP-a/b/c)

The code is not in production, so the transition paths kept for earlier CellPatcher versions are
removed (inventory `compat-sweep-inventory-2026-11-13`). The scientific refusals stay: nothing is
guessed, defaulted or converted. **Breaking changes:**

#### Removed
- **`repeat` alias of `biological_repeat`** (CP-1, Spec ADR 0002 AR11 (6)): `cellpatcher._deprecation`
  is deleted. `CommonConfig(repeat=)`, `PatchRegion(repeat=)`, `ConditionRepeatFolder(repeat=)`,
  `ConditionRepeatResult(repeat=)` are a `TypeError`; the `repeat` attribute is gone;
  `apply_overrides({"common.repeat": ...})` and a `common.repeat` key in a config file are refused;
  `read_patch_table` and `ExportedPatchTorchDataset` refuse a `patches.csv` with a `repeat` column
  instead of reading it as the biological repeat.
- `SINGLE_REPEAT_LABEL` (CP-2): use `SINGLE_BIOLOGICAL_REPEAT_LABEL` (same value).
- `discover_condition_repeat_folders` and `DISCOVER_DEPRECATION` (CP-3), with the helpers only it
  used (`cellpatcher.io.discover_images`): discovery is the preprocessing brick's.
  `ConditionRepeatFolder` stays (the tree run's progress callback).
- `run_patching_from_folders` (CP-4): call `run_patching_pipeline`.
- `PatchRegion.normalization_offset`/`normalization_scale` properties and the `;`-separated
  parameter columns of tables before 2026-10-28 (CP-5): such a column is now an unknown column,
  refused by `read_patch_table`.
- `PatchTensorConfig(scale_policy="auto")` (CP-6): divide-by-dtype-maximum, its
  `ScalePolicyDeprecationWarning` and global warning filter, the `scale_divisor()` helper and each
  dataset item's `scale_divisor` key. `scale_policy` stays required; `"none"` is the only choice.
- Matching options removed in v0.1.1 (`strategy`, `mask_suffixes`, `case_sensitive`,
  `ignore_unrequested_masks`) are no longer refused by name (CP-7): `REMOVED_MATCHING_OPTIONS`,
  `MASK_LAYOUT_HELP`, `refuse_removed_matching`, the `MatchConfig` `InitVar`s and `__setattr__` and
  the `**removed_options` of `run_patching_pipeline`, `run_patching_condition_repeat_tree` and
  `validate_image_and_mask_folders` are deleted. They are now unexpected keywords (`TypeError`).
- Config files without `run_config_version`, and version 1 (CP-8, A15): every reader reads version 2
  only and names the fix; `save_default_config` and `save_config_for_mode` write
  `run_config_version: 2`.
- `common.mask_source`/`mask_label_name` and `normalization.experiment_design` are no longer dropped
  from a config file at their old defaults (CP-9): any of them is an unknown key (`TypeError`).
- Exports normalized at the removed `condition`/`technical_repeat` scopes no longer load as image
  scope (CP-10): they are refused, saying to run CellPatcher again.
- Re-exports at old homes (CP-11): `cellpatcher.statistics.load_plane_statistics`/`open_run`/
  `recorded_image_type`/`statistics_of` (import them from `cellpatcher.run_open`; the package-level
  `cellpatcher.load_plane_statistics` stays) and `cellpatcher.normalization.split_channel_normalization`
  (from `cellpatcher.patch_normalization`).
- The `imageio` fallback for TIFF files (CP-12; `tifffile` is required, so a multi-series TIFF is
  always refused) and the NumPy nearest-neighbour resize fallback (CP-13; `scipy` is required).
- The `is not None` check on the table's `position_id` in `check_planes` (CP-14): normalization's
  `PlaneRecord.position_id` is required.
- The pointed message for `binary_mask_policy="single_object"` (CP-15): it is refused by the
  ordinary choice check.
- `z_policy="max"`/`"mean"`/`"sum"` on Z (Q-CP-b): CellPatcher combines no planes, so the
  projection names are refused for Z, also over one plane (they returned that plane in the dtype
  of the removed projection), in `CommonConfig`, `project_axis` and the preprocessing helpers.
  `"keep"`, `"all"`, `"first"` and `"select"` remain.

#### Changed
- `read_patch_table` requires the full current header (Q-CP-a): a table missing any column
  CellPatcher writes (`cellpatcher.export.written_columns()`) is refused, never read with the field
  at its default. MorphoRelate's hand-made test tables need every column before it pins v0.6.0
  (MorphoEmbed, MorphoObjects, MorphoFeature and fiberfeatures read only tables CellPatcher wrote).
- The config dataclasses are `@dataclass(slots=True)` (Q-CP-c): setting an unknown attribute
  (`cfg.matching.strategy = ...`, a typo) raises `AttributeError` instead of creating an attribute
  nobody reads.
- `ExportedPatchTorchDataset` applies the same full-header rule as `read_patch_table`: a
  `patches.csv` missing any column CellPatcher writes is refused.

#### Fixed
- With `extraction.split_channels=True`, repeated in-memory `image_metadata["channel_ids"]`
  (`["DNA", "DNA"]`) are refused: the IDs are checked with the normalization brick's
  `check_channel_ids` before the `True` shortcut (review finding).
- Every route checks each image's `channel_ids` where `channel_id` is stamped
  (`cellpatcher.ids.stamp_channel_ids`): distinct canonical IDs, and one per C index of an image with a
  C axis. A 2-channel image given `("DNA", "ACT", "TUB")` no longer stamps `c0=DNA`, `c1=ACT`, and
  `("DNA", "DNA")` with a supplied `c` and no split is refused (review of #110).
- The preprocessing helpers check `z_policy`/`t_policy` before looking for the axis, so
  `z_policy="max"` or an unknown `t_policy` is refused on a YX image too (review of #110).

### Breaking (removed, no compatibility alias; #109, owner decisions of 13 November 2026)
- **Channels are chosen by canonical channel ID only, never by position.** `extraction.split_channels`
  no longer takes channel indices (`[1]`, `[0, 2]`): it is `True`, `False` or a list of canonical
  channel IDs (`["DNA"]`). A list of indices is not a valid value (`ValueError` from the config's
  checks). Each ID is the C index it has **in each image**: in a folder or tree run by the run's
  description (`Fov.channel_ids`; an ID some image lacks is still refused by the resolver,
  `A_SCOPE_INCOMPLETE`, before any read), and for in-memory images by `image_metadata["channel_ids"]`
  (refused without them). `ExtractionConfig.split_channel_indices` takes the image's channel IDs. Both
  the list and each image's IDs are checked with the normalization brick's `check_channel_ids`: an ID
  that is not canonical, or one given twice (`["DNA", "DNA"]`, which named C0), is refused.
- `prepare_image_for_patching`/`iter_image_planes_for_patching` lost `channel_policy="select"`/`"first"`
  and `channel_index`; `iter_cell_planes_for_patching` lost `image_channel_index`. The other channel
  policies (`"keep"`, `"repeat_to_rgb"`, `"max"`, `"mean"`) are unchanged.
- `FileRun.channel_indices` and `ResolvedRun.channel_indices` (internal) were removed: a file run's
  selected channels come from each image's own channel IDs.
- **A mask layer is never chosen by its position either, and a label mask has one layer.**
  `CellConfig.mask_channel` was removed, and so were
  `prepare_labels_for_cell_patching(channel_policy=, channel_index=)` and
  `iter_cell_planes_for_patching(label_channel_policy=, label_channel_index=)`. An in-memory label
  array may have a C axis of length 1 (dropped); one of several layers is refused (give each layer as
  its own mask). File runs are unchanged: preprocessing refuses masks with a channel axis.
- `project_axis(..., "C", "first")` is refused: a channel is never taken by its position (`"max"`,
  `"mean"` and `"sum"` over C, and `"first"` over T or Z, are unchanged).
- A `run_config.json` written with a list of channel indices in `split_channels`, or with
  `cell.mask_channel`, is refused when loaded.

### Fixed (#108, issue #107)
- **A partial channel in a normalization group is refused before any read.** A file run normalized at
  a CSV scope (`biological_repeat`, `image`) checks, when the run is opened and from
  `plane_histograms.csv` alone, that every group of the planes it patches has each of its channels in
  every plane (`cellpatcher.scope_check`), and refuses a group that does not with `A_SCOPE_INCOMPLETE`
  before any image is read, with the message the patching gives (the normalization brick's own
  refusal). On Spec fixture `v17` (`PHASE` in 4 of 8 planes of the repeat group `R002`,
  `scope="biological_repeat"`) the run was refused only after 6 `RunInputs.read_plane` calls, leaving
  5 patch files without `patches.csv` or `run_config.json`; it is now refused with 0 reads and nothing
  written. Nothing is fitted up front: no finite pixels and zero spread are still refused by the
  patching, only for a group a kept patch uses. Every route that opens a file run checks it, so the
  notebook's preview and table of group parameters refuse such a run with the same message (they
  listed the group as a problem row before).
- Not changed: a run that stops for another reason after exporting some patches (a failing image, a
  full disk) can still leave those files without their tables (owner decision, 13 November 2026).

### Changed
- Dependencies: preprocessing `v0.5.3` (tag `3aa3b25`; was `v0.5.2`), a pin release that pins
  normalization `v0.6.0` and changes nothing in the package API; normalization `v0.6.0` (tag `95e1d6d`;
  was `v0.5.0`), which only adds new modules (`stain`, `stain_presets`, `optical_density`,
  `scalar_inputs`) and an optional `histology` extra that CellPatcher neither uses nor installs (its legacy API and `plane_histograms.csv`
  schema 5 are unchanged). Both are checked by `tests/test_dependency_pins.py` (release tags only).
- The notebook's "Split channels" list offers the run's canonical channel IDs (every image's, in order
  of first appearance; `RunSummary.channels`) and passes the IDs chosen, instead of the first image's
  channel names by position (#109).
- Installer pins (#106): Pillow `13.0.0` and JupyterLab `4.5.11` in `requirements.txt`,
  `requirements_gpu.txt` and `environment.yaml` (regenerated from the notebooks' `requirements.yaml`).

### Migration
- Replace `split_channels=[i, ...]` by the IDs of those channels in the run's description; for
  in-memory images give `image_metadata=[{"channel_ids": (...)}, ...]`.
- Drop `cell.mask_channel` and give each label layer as its own mask.
- Write a new `run_config.json` for a run whose saved one lists channel indices or sets
  `cell.mask_channel`: it is refused when loaded.
- Nothing to migrate for #107: a run with a channel that only some planes of a normalization group
  have was already refused (`A_SCOPE_INCOMPLETE`, v0.5.0); it is now refused before any image is read
  or file written.
- Preprocessing v0.5.2 runs need not be re-run: preprocessing v0.5.3 reads them as they are.
- Code that used a transition path removed by #110 moves to the current name given above (`biological_repeat`, `SINGLE_BIOLOGICAL_REPEAT_LABEL`, `run_patching_pipeline`, `cellpatcher.run_open`, `cellpatcher.patch_normalization`); config files need `run_config_version: 2`; a hand-made `patches.csv` needs every column CellPatcher writes (`cellpatcher.export.written_columns()`); exports normalized at the removed `condition`/`technical_repeat` scopes are made again.
- `z_policy="max"`/`"mean"`/`"sum"` on Z: use `"keep"`, `"first"` or `"select"`, or record the Z
  projection as a morphobricks-preprocessing step. An export whose `run_config.json` records one of
  them is no longer a valid CellPatcher setting.
- `PatchTensorConfig(scale_policy="auto")`: use `"none"` and scale the tensors yourself; dataset items
  no longer carry `scale_divisor`.
- Delete `common.mask_source`, `common.mask_label_name` and `normalization.experiment_design` from
  config files (each is now an unknown key, `TypeError`).
- Code that sets an attribute the config classes do not have now gets `AttributeError` (slots): fix
  the name.
- Regenerate a `patches.csv` that has a `repeat` column or `;`-separated normalization parameter
  columns: it is refused.
- Bricks that pin CellPatcher pin `v0.6.0` together with preprocessing `v0.5.3` and normalization
  `v0.6.0`.

---
## [0.5.0] - 2026-11-12 - Preprocessing v0.5.2, normalization v0.5.0: channels by canonical ID, parent-label masks (Stage 2 W3)

The v0.5.0 release (12 November 2026, approved by the owner). It pins preprocessing `v0.5.2` (core and
`zarr` extra; was `v0.5.1`) and normalization `v0.5.0` (was `v0.4.0`), the tag preprocessing `v0.5.2`
pins (owner decision D-h; pip refuses two different direct URLs for one package). `__version__`,
`setup.py` and every notebook (`RELEASE_TAG`, `current_version`, `notebook_latest_versions.yaml`) are
`0.5.0`. It carries #104. Owner policy of 2026-11-10 (Spec ADR 0002 AR10): no backward compatibility
for the removed behaviour below; old tables and runs are refused, not converted. The MorphoBricks-Spec
test material is re-vendored at `69a58b3` (fixtures v38, v39, i136-i139). For unchanged inputs the
exported outputs are identical to v0.4.0 apart from the normalization column names.

### Breaking
- **`patches.csv` normalization columns are named by channel ID, not by C index** (normalization
  v0.5.0, Spec ADR 0003 HV2). `Normalization_Offset_C<i>`/`Normalization_Scale_C<i>` become
  `Normalization_Offset_<ID>`/`Normalization_Scale_<ID>`, one pair per canonical channel ID in sorted
  ID order (a file run: the description's IDs, `Fov.channel_ids`; in memory without IDs: `C<i>` by
  position, `R`/`G`/`B` for RGB). Two columns are new, before them: `normalization_parameters_version`
  (`2`) and `normalization_channels` (the patch's channel IDs in its own C order, `;`-separated, for
  example `ACTIN;DNA`). Every channel is normalized with the parameters of its ID, never by position,
  including split channels and raw patch files normalized on load. Code that reads these columns by
  name or position must change.
- **Old tables are refused, never converted.** A `patches.csv` written before normalization v0.5.0
  (CellPatcher 0.4.0 or earlier: C-index columns without `normalization_parameters_version`, or the
  `;`-separated `normalization_offset`/`normalization_scale` columns) is refused on load
  (`load_exported_patch`, `iter_exported_patches`, `ExportedPatchTorchDataset`) with "run CellPatcher
  again". The refusal comes before any patch file is read (08e5ae9).
- **Preprocessing v0.5.1 runs are refused.** Preprocessing v0.5.2 (manifest version 5) and
  normalization v0.5.0 are required; a run of an earlier preprocessing is refused
  (`preprocessing_run_refused`), and `plane_histograms.csv` is read as schema 5 only.
- **A `parent_labels` mask is never an object set.** In cell mode the resolver refuses it
  (`A_MASK_NOT_INSTANCES`), with or without `cell.binary_mask_policy`; the hint no longer offers the
  policy, and a policy on such a mask is a `ValueError` naming it. In random mode the mask is read as
  an area (every non-zero pixel inside) with a shown warning, and recorded (see Added).
- **A channel that only some planes of a fitted group have is refused** (`A_SCOPE_INCOMPLETE`);
  images of different channel counts in one normalized run are still refused. An image whose own
  channel IDs (`Fov.channel_ids`) differ from those of its `plane_histograms.csv` rows is refused
  (`channel_id_mismatch`).

### Added
- `PatchRegion.normalization_channels` and the `normalization_channels` column: each patch keeps its
  own C order of channel IDs.
- `cellpatcher.patch_normalization`, a pure module holding `PatchNormalization` (re-exported) and
  `refuse_earlier_parameter_row`.
- `run_config.json` records `preprocessing.mask_conversions` when a `parent_labels` mask was read as
  an area in random mode (conversion `parent_labels_as_area`); instance and binary areas record
  nothing.
- Resolver refusals (`A_MASK_UNCHECKED`, `A_SCOPE_INCOMPLETE`) for the sampling mask now come before
  any read. CellPatcher declares no `parent_labels_support`.

### Fixed (review of #104)
- `20f804b`: a repeated channel ID, or text that is not a channel ID, in an in-memory image's
  `image_metadata["channel_ids"]` is refused before a patch-scope fit, naming the image and the
  setting. Before, the brick's error was caught as "zero intensity spread" and every patch was
  discarded with a misleading warning.
- `08e5ae9`: loading raw exported patches refuses a row of an earlier table before its file is read,
  with what to do ("run CellPatcher again"), not the brick's "Fit the parameters again", which a
  CellPatcher user cannot act on.
- `adf86f6`: a test gives DNA and ACTIN disjoint pixel ranges and checks every normalization scope
  of the Spec fixture v04 (split and not) against parameters pooled by ID; a mutation applying
  parameters by position fails it. The biological-repeat scope had no such check.

### Changed
- Dependencies: preprocessing `v0.5.2` (tag `6d81bcf`; was `v0.5.1`), normalization `v0.5.0` (was
  `v0.4.0`), both checked by `tests/test_dependency_pins.py` (release tags only).
- Docs: `docs/normalization.md`, `docs/normalization_contract.md` and
  `docs/configuration_reference.md` describe the ID-named columns and the parent-label rule.

### Migration
- Re-run preprocessing `v0.5.2` on the experiment (describe and publish it in the preprocessing
  notebook first) and give CellPatcher that run's output folder; a run of preprocessing `v0.5.1` or
  earlier is refused.
- Re-run CellPatcher to write every `patches.csv` you want to reload or train from: a table written
  by v0.4.0 or earlier is refused, not converted.
- Code that reads `Normalization_Offset_C<i>`/`Normalization_Scale_C<i>` must read
  `Normalization_Offset_<ID>`/`Normalization_Scale_<ID>` (the IDs are in `normalization_channels`),
  and check `normalization_parameters_version`.
- Do not use a `parent_labels` mask as the cell-mode object set; use an `instances` mask (or a
  `binary` one with `cell.binary_mask_policy`).
- Bricks that pin CellPatcher pin `v0.5.0` together with preprocessing `v0.5.2` and normalization
  `v0.5.0`.

---
## [0.4.0] - Preprocessing v0.5.1, the resolver, one shared mask labeller (Stage 2 W2: CP-4, CP-3, CP-2)

The v0.4.0 release. It pins preprocessing `v0.5.1` (core and `zarr` extra; was `v0.5.0`) and
normalization `v0.4.0` (was `v0.3.4`), the tag preprocessing `v0.5.1` pins (owner decision D-h; pip
refuses two different direct URLs for one package). `__version__`, `setup.py` and every notebook
(`RELEASE_TAG`, `current_version`, `notebook_latest_versions.yaml`) are `0.4.0`. It carries #99
(CP-4), #100 (CP-3) and #101 (CP-2). Owner policy of 2026-11-10 (Spec ADR 0002 AR10): no backward
compatibility for the removed behaviour below; old settings are refused, not converted. Instance
masks give the same patches as v0.3.0: on the Spec fixtures `v03 v13 v30 v33` (grid, no/image/
biological-repeat normalization) and `v07` (cell mode, instance masks) every exported patch file,
`images.csv` and `positions.csv` is byte-identical to v0.3.0, and `patches.csv` only gains the
`channel_id` column.

### Breaking
- **A binary mask is an object set only with an explicit `cell.binary_mask_policy`** (Spec ADR 0002
  AR5, AR11 (4); P27). There is no default: `binary_mask_policy` is `None` unless set to
  `"connected_components"`. In a file run, cell mode asks the run's resolver for its object set by
  mask ID (`MaskRequest(<mask ID>, "objects", cell.binary_mask_policy)`); a mask the description
  declares `binary` is refused without the policy (`A_MASK_NOT_INSTANCES`) before any pixel is read.
  Before, such a 0/1 mask was silently one object. A policy on an `instances` mask is refused
  (`ValueError` naming `cell.binary_mask_policy`); an `instances` mask is used as stored, never
  relabelled (D47: an `instances` mask holding 0 and 1 is one object). In memory, a boolean mask is
  the binary one and follows the same rule.
- **In memory, an integer mask with `cell.binary_mask_policy` is refused** (#103). Only a boolean
  mask is binary in memory; an integer mask is instances, used as stored (D47: a 0/1 integer mask is
  one object), so the policy has nothing to convert. Before, `run_patching` (`mode="cell"`), the
  object scan (`scan_cell_objects`, `scan_cell_patch_size`) and `CellSegmentationStrategy` called
  directly silently ignored the policy and gave one object; they now raise a `ValueError` naming the
  image and the fix (pass `mask != 0` to label it, or leave the policy `None`), before any output is
  written. File runs are unchanged (the resolver labels a `binary` mask and refuses the policy on an
  `instances` one).
- **`binary_mask_policy="single_object"` is removed.** It was the implicit default and only meant
  "refuse a boolean mask", which `None` now does. It is refused by name, in code and in a saved
  `run_config.json`.
- **8-connected labelling by default** (owner decision of 2026-11-11). The one shared labeller,
  `cellpatcher.label_objects(mask, policy, connectivity)`, labels a binary mask's connected
  components; `cell.binary_mask_connectivity` is `2` (8-connected) by default and `1`
  (4-connected) on request; `cellpatcher.BINARY_MASK_CONNECTIVITY` is `2`. A boolean mask labelled
  in v0.3.0 (4-connected) can give fewer objects now where objects touch only at a corner.
- **Cell-mode resolver refusals** stop a file run before any read, each with its code:
  `A_MASK_NOT_INSTANCES`, `A_MASK_UNCHECKED` (masks the mask step has not checked, "k of n files")
  and `A_SCOPE_INCOMPLETE` (a mask some image lacks, "present in k of n"; an undeclared mask ID is
  0 of n). An image without its label image is now `A_SCOPE_INCOMPLETE` (was CellPatcher's own
  "recorded no mask").
- **The declared image type wins.** Each position's image type is the one its unit declares in the
  description (`Fov.image_type`: `rgb`, or `channels`, normalized per channel as `"fluorescence"`).
  A `normalization.image_type` that contradicts it is refused naming both (`image_type_differs`), at
  every scope of a file run (before: the CSV scopes only, and a run that recorded no type let the
  setting decide). A run that declares mixed types is refused (`image_types_mixed`).
  `RunSummary.image_type` is a `str`, never `None`.
- **Preprocessing v0.5.1 reads manifest version 4 only.** An older run is refused
  (`preprocessing_run_refused`, no longer a traceback); a run without a published description is
  refused by `RunInputs.open` itself (`A_DESCRIPTION_REQUIRED`, as before).
- **`patches.csv`** has a new last column, `channel_id` (after `square_index`; every other column
  keeps its place). In the cell runs, the dynamic `mask_fraction_*` columns come after it.

### Added
- **Channels by canonical ID** (CP-3, G2-id): `extraction.split_channels` may name channel IDs of
  the run's description (for example `["DNA"]`). A file run resolves them per image through the
  resolver, so one ID may be a different C index in another image; an unknown ID is refused
  (`A_SCOPE_INCOMPLETE`, nothing selected). A list mixing IDs and indices, an empty or repeated ID,
  and an ID list for in-memory images are refused. `patch_id` is unchanged (it keeps `c` and is
  never parsed).
- `PatchRegion.channel_id` and the `channel_id` column: the canonical ID of the patch's `c` in its
  own image (`Fov.channel_ids`), for index selections and `True` too; empty for a patch without `c`.
- `matching.mask_id`: the description's mask ID of the cell-mode object set. When `None`, the
  description's one mask of `matching.mask_type` (or of the run's only type) is used; given
  together, the two must name the same mask.
- `run_config.json` records the mask ID read (`matching.mask_id`), `cell.binary_mask_policy` and
  `cell.binary_mask_connectivity`. Nothing is written to `morphobricks.toml`.
- `cellpatcher.label_objects`, `CONNECTIVITIES` and `BINARY_MASK_CONNECTIVITY`: the one labeller
  every route calls for a recorded `binary_mask_policy` (MorphoFeature MF-3, fiberfeatures FF-1,
  MorphoRelate MR-2). Its hand-written goldens are `tests/fixtures/shared_labeller/golden.json`.

### Changed
- Dependencies: preprocessing `v0.5.1` (tag `8726cb4`; was `v0.5.0`), normalization `v0.4.0` (was
  `v0.3.4`), both checked by `tests/test_dependency_pins.py` (release tags only).
- MorphoBricks-Spec `b4b1008` is vendored in `tests/spec_fixtures` (fixtures unchanged).
- The test helpers describe each test's images before the run, from preprocessing's preflight.
- Docs: RGB support stated (P24), the image-type rule, the mask rule, channel IDs.

### Migration
- Re-run preprocessing `v0.5.1` on the experiment (describe and publish it in the preprocessing
  notebook first) and give CellPatcher that run's output folder; a run of preprocessing `v0.5.0` or
  earlier is refused (`preprocessing_run_refused`).
- Remove `binary_mask_policy="single_object"` from code and from saved `run_config.json` files
  (`None` is its meaning). For a mask declared `binary` that should be split into objects, set
  `cell.binary_mask_policy="connected_components"` (the notebook's "The mask is binary: label its
  connected components (8-connected)"); set `cell.binary_mask_connectivity=1` to keep v0.3.0's
  4-connected labels. For an `instances` mask, leave the policy `None`.
- Drop any `normalization.image_type` that contradicts the description's declared unit type, or fix
  the description.
- Code that reads `patches.csv` by position (not by column name) must allow the new last column,
  `channel_id`.
- Bricks that pin CellPatcher pin `v0.4.0` together with preprocessing `v0.5.1` and normalization
  `v0.4.0`; they call `cellpatcher.label_objects(mask, selection.conversion,
  BINARY_MASK_CONNECTIVITY)` for a `binary` `MaskSelection` with a conversion, record `(mask_id,
  conversion, connectivity)`, and compare with the golden.

---
## [0.3.0] - Preprocessing v0.5.0, every run described (Stage 2 CP-1)

The v0.3.0 release. It pins preprocessing `v0.5.0` (core and `zarr` extra; was `v0.4.0`) and keeps
normalization at `v0.3.4`, the tag preprocessing `v0.5.0` pins (owner decision D-h; pip refuses two
different direct URLs for one package). `__version__`, `setup.py` and every notebook (`RELEASE_TAG`,
`current_version`, `notebook_latest_versions.yaml`) are `0.3.0`. Owner policy of 2026-11-10: no
backward compatibility for the removed behaviour below. Everything under `0.2.0` applies as before.

### Breaking
- **Every run needs a published description.** A preprocessing run whose manifest records no
  published experiment description is refused when it is opened, with code `A_DESCRIPTION_REQUIRED`
  (Spec ADR 0002 AR10), on every route: tree, folder and in-memory runs, the CSV normalization
  scopes, `validate_image_and_mask_folders`, the notebooks' check. Nothing is written. Preprocessing
  `v0.5.0` still writes an undescribed run (with a warning); CellPatcher refuses it.
- A described run's image without a `repeat_group`, `condition_id` or `technical_repeat_id` is refused
  (`described_run_missing_id`); `positions.csv` carries the three IDs as the description gives them.
- **`NormalizationConfig.experiment_design` is removed**, with `experiment_design_path` and
  `load_experiment_design`. The `biological_repeat` scope pools by each image's `Fov.repeat_group`,
  read through `RunInputs`; the derived `experiment_design.csv` is never read back. A saved
  `run_config.json` that names `normalization.experiment_design` is refused (a `null` value loads).
- Refusals renamed or added: `image_not_in_design` is now `image_not_in_description`;
  `missing_repeat_group` and `repeat_group_conflict` are new; `missing_experiment_design` and the
  design checks no longer exist.
- **`run_config.json`**: `normalization_inputs` records `description_sha256` (the SHA-256 of the
  published description) instead of `experiment_design_file` and `experiment_design_sha256`, and
  `manifest_version` is `"4"` for a run of preprocessing `v0.5.0`.
- The CLI-only route (`check`, `design`, `run`) is no longer offered in the notebooks: the
  description is published in the preprocessing notebook.

### Changed
- Dependencies: preprocessing `v0.5.0` (tag `3f10545`; was `v0.4.0`), normalization `v0.3.4`
  (unchanged, checked by `tests/test_dependency_pins.py`, which now also requires the preprocessing
  pins to be a release tag, not a commit).
- The notebooks' step 1 and the troubleshooting name preprocessing notebook version 0.5, the
  described run and `A_DESCRIPTION_REQUIRED`.
- The docs treat T and Z separately (#94): `z_policy="all"` no longer reads as patching every Z
  plane; Z>1 is refused under every `z_policy`. No behaviour changed.

### Tests
- MorphoBricks-Spec `6d22761` is vendored in `tests/spec_fixtures` (`tests/test_spec_pin.py`, the
  weekly spec-freshness workflow and a `vendor.py --check` CI job). The test helpers describe their
  own images (`describe_experiment`; `preprocess`, `run_described` and `preprocessed_tree` take
  `representations`, for example `{"nuclei": "binary"}`; a binary mask is no longer described as
  instances by default).

### Migration
- Describe the experiment and publish its description in the preprocessing notebook (v0.5) first,
  run preprocessing again, and give CellPatcher that run's output folder. A run made before
  (undescribed, or by preprocessing `v0.4`) is refused: `A_DESCRIPTION_REQUIRED`, or
  `preprocessing_run_refused` for a manifest `RunInputs` no longer reads.
- Remove `normalization.experiment_design` from code and from saved `run_config.json` files; the
  `biological_repeat` scope needs no file, only the description's repeat groups.
- Code that matched `image_not_in_design` or `missing_experiment_design` matches the new codes.
- Bricks that pin CellPatcher pin `v0.3.0` together with preprocessing `v0.5.0` and normalization
  `v0.3.4`.

---
## [0.2.0] - Preprocessing v0.4.0, normalization v0.3.4, strict settings

The v0.2.0 release. It pins preprocessing `v0.4.0` and normalization `v0.3.4`, the tag preprocessing
`v0.4.0` pins (owner decision D-h), and carries the changes since `v0.2.0rc3` described below.
Everything described under `0.2.0rc1` to `0.2.0rc3` applies to this release.

### Summary
- Dependencies: preprocessing `v0.4.0` (core and `zarr` extra; was `v0.4.0rc5`), normalization
  `v0.3.4` (was `v0.3.3`). `__version__`, `setup.py` and every notebook (`RELEASE_TAG`,
  `current_version`, `notebook_latest_versions.yaml`) are `0.2.0`.
- **2-D planes only.** Preprocessing `v0.4.0` refuses images with Z > 1 (Z = 1 is allowed; T > 1
  needs masks with the same T). CellPatcher reads runs only through that brick, so a Z-stack must be
  projected by preprocessing first. The tests that built fresh Z > 1 runs now use Z = 1 or T > 1
  equivalents, or assert the refusal (#83; removing the dead Z code is post-release work).
- **Strict settings (#82, #84).** No scientific setting is coerced any more: `True`/`False`, text,
  NaN and infinity are refused where a number or a flag is expected, for every section of the
  configuration (`mode`, common, cell, random, whole_fov, grid, filters, export, extraction,
  matching and normalization), at construction and again where a run uses the setting
  (`run_patching`, `iter_patch_arrays`, `scan_cell_objects`, and the folder and tree routes before
  any file is read). Integer settings accept Python and NumPy integers, never floats such as `16.0`.
  `min_mask_fraction` follows the same rule (#80). `cell.mask_channel` is `None` or an integer >= 0
  (`True`, `"1"` and `1.9` used to select channel 1).
- `NormalizationConfig.percentile` and `clip` keep the numbers as given; they are no longer cast to
  `float`. Some error messages changed.
- The fitted cell `side` is an integer (checked; preprocessing and the strict settings refuse `64.0`).

### Migration
- Code or a saved `run_config.json` that passed a float (`patch_size=64.0`), a bool or text for a
  numeric setting now raises `ValueError` naming the setting; pass an integer or a number.
- Experiments with Z > 1 must be projected (or reduced to Z = 1) by preprocessing `v0.4.0` before
  CellPatcher reads them.
- Bricks that pin CellPatcher pin `v0.2.0` together with preprocessing `v0.4.0` and normalization
  `v0.3.4`: pip refuses two different direct URLs for one package.

---
## [0.3.0] - The docs treat T and Z separately: z_policy="all" no longer reads as patching every Z plane (#94)

#### Fixed
- `docs/preprocessing.md`, the configuration reference, the normalization docs, the README, the notebook
  and the `prepare_labels_for_cell_patching` docstring still said `z_policy="all"` patches every plane,
  and the docstring recommended `select`, `first` or `all` for a Z stack. Every route refuses Z>1 since
  #83. The text now separates T (`all`, `first`, `select` work) from Z (Z=1 passes; Z>1 is refused under
  every `z_policy`; project or select first with `convert --project` in morphobricks-preprocessing). The
  cell-mode mask message adds the same note for a Z mask axis. No behaviour changed. Test:
  `tests/test_docs_z_policy.py` fails on a paragraph that pairs `z_policy` with `"all"` without saying
  that Z>1 is refused.

---
## [Unreleased] - A sampling mask filters random draws only when it excludes them (matrix finding F8, for 0.2.0)

The cross-brick matrix run of 2026-11-03 (finding F8) found that a random-mode run given a mask
with `min_mask_fraction=0` cut other rectangles than the same run without one: at 0 every draw
without a mask pixel was rejected (the "any overlap" rule), and each rejected draw shifted the
draws after it. Owner decision: a mask with no fraction keeps the any-overlap rule (today's
results); an explicit 0 means the mask removes nothing. MorphoFeature cuts random sets without a mask, so its `patch_id`s matched a
CellPatcher run only when that run had no mask either.

### Changed
- **`RandomConfig.min_mask_fraction` defaults to `None` (was `0.0`).** `None` is the any-overlap
  rule (a draw needs one mask pixel); an explicit `0` is a mask that excludes nothing.
- **Random rectangles depend only on the seed, the FOV key and plane (`random.seed_scope`), the
  plane's shape, the patch size and a mask filter that excludes draws.** The draw sequence is
  documented in `cellpatcher.strategies.random`: one stream, `numpy.random.default_rng(seed)` with
  the image's seed (`ids.random_seed`, unchanged); every draw takes `y0` and then `x0`, whatever
  the mask. At an explicit `min_mask_fraction=0` a mask excludes nothing: the first `n_patches` draws are
  the patches, the same with and without a mask (the mask is still checked: 2-D, the plane's
  shape). At a fraction above 0 the patches are the stream's draws whose share of mask pixels
  reaches it, in order; a rejected draw is still consumed. Only then can a plane run out of
  attempts (`SamplingExhaustedError`, as before).
- A mask given with an explicit `min_mask_fraction=0` gives a `UserWarning` that it excludes no
  rectangle.

### Unchanged (checked bit for bit against `main` 40a68b1)
- Every run without a mask: the same `patches.csv`, `images.csv`, `run_config.json` and patch
  files, in memory and in file runs, for every seed scope and plane policy.
- **Every run with a mask and no `min_mask_fraction` (the default, the notebooks' "Sample only
  inside the masks" included)**: the same rectangles and `patch_id`s as before.
- Every run with a mask and `min_mask_fraction > 0`: a draw reaching a positive fraction always
  had a mask pixel, so the former rule rejected nothing more.

### Migration notes
- **`patch_id`s and rectangles change for random runs given a mask and an explicit
  `min_mask_fraction=0`** (`run_patching(..., masks=...)`, a random file run with a masks folder or
  `matching.mask_type`, a MorphoFeature random set with a `sampling_mask` whose fraction is passed
  as 0). Their rectangles are now
  those of the run without the mask, and may lie outside it. Re-run them; patches exported before
  keep their ids, and code that joins patches across the two versions must not mix them.
- **To keep the former rule**, leave `min_mask_fraction` unset (or set `1 / patch_size**2`): it keeps
  exactly the draws with at least one mask pixel and gives the former rectangles and ids bit for
  bit (`tests/test_random_masks.py`). Any other positive fraction filters as before.
- An empty mask at an explicit 0 no longer raises `SamplingExhaustedError`; it filters nothing.
- A random file run given a masks folder with two mask types still needs `matching.mask_type`:
  the mask is read (its `mask_file` is recorded) even when it excludes nothing.

---
## [0.2.0rc3] - Preprocessing v0.4.0rc5, normalization v0.3.3

This release candidate pins preprocessing `v0.4.0rc5` and normalization `v0.3.3` (#78) and carries
the audit round 2 fixes (#77) and the cross-brick test's Z/T mask message (#76), described below.
As for the earlier release candidates, no installer is built for it: install it with pip or on
Google Colab (`docs/developer_notes.md`).

### Summary
- **`patch_id` changes** for 2-D images in mixed runs (a `YX` image beside `ZYX` images loses
  `z000`) and for OME-Zarr images with T or Z of length 1 under `t_policy`/`z_policy` `"all"`,
  `"first"` and `"select"` (they gain `t0000`/`z000`; under `"keep"` they stay out). Ids of runs
  whose images share their roles are unchanged (#77, A-M1).
- `run_config.json`'s `preprocessing.layout` records each image's own layout (`images`) when the
  layouts of a run differ (#77, A-M1).
- `discover_condition_repeat_folders` is deprecated (#77, A-m4).
- The design of an unfinished but valid preprocessing publication is read (#77, A-m2); a cell-mode
  run with Z or T masks names `z_policy`/`t_policy` (#76, F7).
- Dependencies: preprocessing `v0.4.0rc5`, normalization `v0.3.3` (#78).

### Changed (#78)
- CellPatcher requires `morphobricks-preprocessing` `v0.4.0rc5` (core and `zarr` extra; was
  `v0.4.0rc4`) and `morphobricks-normalization` `v0.3.3` (was `v0.3.2`), the tag preprocessing
  `v0.4.0rc5` pins (owner decision D-h). `__version__` and `setup.py` are `0.2.0rc3` (`main` after
  rc2 still reported `0.2.0rc2`), and every notebook installs `v0.2.0rc3` (`RELEASE_TAG`,
  `current_version`, `notebook_latest_versions.yaml`).
- **A `patches.csv` row is read at the scope its run recorded.** Normalization `v0.3.3`
  (its #37) refuses parameter columns whose `normalization_scope` differs from the settings'
  scope; CellPatcher read every row with the default `"image"` scope, so rows of the
  `biological_repeat` and `patch` scopes could no longer be read back (`read_patch_table`,
  `iter_exported_patches`, raw files normalized on load). It now passes the scope of the row's
  `run_config.json` (`"image"` when that names none). Rows of earlier tables, with `;`-separated
  `normalization_offset`/`normalization_scale`, which CellPatcher converts itself, are checked the same way.
- **Raw patches of the removed `condition` and `technical_repeat` scopes still normalize on
  load.** Normalization `v0.3.3` refuses these scopes as unknown. As CellPatcher's policy has
  been since they were removed (contract §7, normalization brick N29), their rows are read from
  their own offset and scale columns: with the brick's column reader, as image-scope columns,
  keeping their recorded scope, which must be the run's. Nothing is refitted or substituted.
- `run_config.json` records `normalization_inputs.manifest_version` `"3"` for a preprocessing
  run with `--verify-content` (preprocessing `v0.4.0rc5`), `"2"` otherwise; both are read through
  `RunInputs` and give the same patches (`tests/test_run_inputs.py`).

### Migration notes (from rc2)
- **Re-run mixed file runs** (2-D beside 3-D images) and runs of OME-Zarr images with T or Z of
  length 1 under `"all"`, `"first"` or `"select"` to get the new ids; patches exported before keep
  theirs. Code that joins patches across the two versions by `patch_id` must not mix them.
- **Read back a run with the `run_config.json` it wrote.** A row whose `normalization_scope`
  differs from that file's scope is now refused (`ValueError` naming both), never read as the
  run's; a table whose rows or `run_config.json` were edited by hand may be refused.
- **Bricks that pin CellPatcher** pin `v0.2.0rc3` together with preprocessing `v0.4.0rc5` and
  normalization `v0.3.3`: pip refuses two different direct URLs for one package, so `v0.2.0rc2`
  (preprocessing `v0.4.0rc4`, normalization `v0.3.2`) cannot be installed beside them.
- Replace `discover_condition_repeat_folders` with a preprocessing run's `RunInputs` (`fovs()`,
  `read_mask`), or `run_patching_condition_repeat_tree` with `common.preprocessing_run`.

### What preprocessing rc5 and normalization v0.3.3 change for CellPatcher users
CellPatcher reads every file run through `RunInputs` and discovers images with the brick's
`discover_experiment`, so the brick's new refusals reach CellPatcher runs with the brick's reason
(preprocessing `CHANGELOG.md` at `79dd68e`, normalization `README.md` "Migrating to v0.3.3" at
`320f304`):
- **Mount points** below the experiment or masks folder (`mounted_folder`) are refused by
  discovery and by `RunInputs` (`preprocessing_run_refused`). Copy the files into the experiment,
  or select the mounted folder itself.
- **`position_id`** is required in a version 2 manifest, equal to the image's name without its
  extension (D85), the `position_id` CellPatcher gives every patch; runs written by rc1 to rc4
  open unchanged, a hand-edited manifest may not.
- **Strict runs** (`--verify-content`) have manifest version 3, read as above; rc4 and earlier
  refuse them, so a strict run needs CellPatcher `v0.2.0rc3`.
- CellPatcher reads neither the mask report (`mask_relationships.json`, whose tie count
  `ambiguous_parent` is new in report version 3) nor the intensity warnings (the new
  `channel_without_finite_pixels`): the preprocessing run shows them. The warning
  `hard_linked_file` is not repeated by CellPatcher either. Cell mode reads the masks the run
  paired; nothing changes for its patches.
- Normalization `v0.3.3` gives bit-identical parameters for valid statistics and refuses corrupt
  or ambiguous ones (a `plane_histograms.csv` with no rows or a repeated `plane_id`, plane `z` or
  `t` that are not whole numbers 0 or above, a non-finite offset or a scale not above 0).

### Each image of a file run is read in its own roles (#77, audit round 2, A-M1)

#### Changed
- **`patch_id` changes for 2-D images in mixed runs.** A folder or tree run read every image in
  one layout per run: Z (or T) when *any* image had more than one plane along it. A `YX` image
  patched beside a `ZYX` image therefore got `z0=0` and `z000` in its `patch_id`, other random
  rectangles with `seed_scope="plane"` and `(1, h, w)` arrays under `z_policy="keep"`, and
  `z_policy="select"` refused the run. Owner decision of 2026-11-03: an axis is in an image's plane
  choices and ids only if *that image* has the role, whatever else is in the run (the rule
  MorphoFeature's run planes follow). Such an image now gets the ids, rectangles and arrays it gets
  alone (`ctrl/rep1/single/a/grid-...`, `z0` empty), equal to MorphoFeature's `cut_patch_set` ids,
  and `z_policy="select"` applies only to the images with Z. Ids of runs whose images share their
  roles do not change. Re-run a mixed run to get the new ids; patches exported before keep theirs.
- An OME-Zarr image records T and Z of length 1: a `t_policy`/`z_policy` that chooses planes
  (`"all"`, `"first"`, `"select"`) now names them (`t0000`, `z000`), as MorphoFeature does; before,
  they were left out because no image had more than one plane along them. Under `"keep"` nothing
  changes (a kept axis of length 1 stays out of the arrays and ids).
- `run_config.json`'s `preprocessing.layout` maps each image's path to its own `image` and `mask`
  layout (`images`) when the images' layouts differ, and exported patches are normalized on load in
  their own image's axes; a row whose `source_relative_path` names none of those images is refused
  (its axes are unknown), never given the run's union of axes. A run of one layout is recorded as before.
- Every image of a file run is patched one at a time (the path plane policies already took), so
  `z_policy="keep"` reads one image at a time too. Tests in `tests/test_mixed_run_layouts.py`
  (from the audit probes p1 and p3, with a parity check against MorphoFeature's `cut_patch_set`
  as it calls CellPatcher at MorphoFeature 4f25a79, run in every job: MorphoFeature is private, so CI
  cannot install it).

### The design of an unfinished publication is read (#77, audit round 2, A-m2)

#### Fixed
- `normalization.scope="biological_repeat"` read `<output>/experiment_design.csv` itself, so a
  preprocessing run whose publication was unfinished but valid (the manifest's design still in
  `<output>/.publish`, which `RunInputs.open` accepts) was refused with `changed_experiment_design`.
  The design is now found with the preprocessing brick's `published_path`, as `RunInputs` finds it,
  and still read with `read_confirmed_design` against the manifest's SHA-256. Test in
  `tests/test_design_publication.py`.

### `discover_condition_repeat_folders` is deprecated (#77, audit round 2, A-m4)

#### Deprecated
- `cellpatcher.discover_condition_repeat_folders` emits a `DeprecationWarning` and will be removed.
  Its `mask_folder` mirrors each leaf under `mask_root_path` (`mask_root/<leaf>`), a pairing the
  preprocessing run does not use, and no CellPatcher run calls it since CP-2a. It is a listed public
  interface (AGENTS.md), so it keeps its results until removal. Read a preprocessing run's images,
  FOV keys and masks instead (`RunInputs.open(run).fovs()`, `read_mask`), or patch them with
  `run_patching_condition_repeat_tree` and `common.preprocessing_run`. Test in
  `tests/test_deprecations.py`.

### The Z/T mask message names the real options (#76, cross-brick test F7)

#### Fixed
- A cell-mode run whose masks have a Z or T axis (e.g. a `ZCYX` file run with `ZYX` masks) and
  the default `common.z_policy="keep"` failed with "mask_channel is required ... Set
  config.mask_channel and config.common.mask_axes", but a file run refuses `common.mask_axes`
  and `mask_channel` selects a label channel, not a plane. The message now names the mask axes
  and shape and the options that work: `common.z_policy`/`common.t_policy` (`"all"`, `"first"`,
  `"select"`), or 2-D (`YX`) masks (in a file run, the preprocessing run's masks). Behaviour is
  unchanged: the same inputs are refused, before any patch. Tests in
  `tests/test_plane_policies.py`.

## [0.2.0rc2] - Preprocessing v0.4.0rc4

Owner decision of 2026-11-03: every brick is aligned on preprocessing `v0.4.0rc4` through
CellPatcher `v0.2.0rc2`. This release candidate also carries CP-4 and the LabConstrictor template
sync below. As for `v0.2.0rc1`, no installer is built for it: install it with pip or on Google
Colab (`docs/developer_notes.md`).

### Changed
- CellPatcher requires `morphobricks-preprocessing` `v0.4.0rc4` (core and `zarr` extra; was
  `v0.4.0rc2`). Its normalization pin is unchanged (`v0.3.2`). Every notebook installs
  `v0.2.0rc2` (`RELEASE_TAG`, `current_version`, `notebook_latest_versions.yaml`).
- Bricks that pin CellPatcher pin `v0.2.0rc2` together with preprocessing `v0.4.0rc4`: pip
  refuses two different direct URLs for one package, so `v0.2.0rc1` (preprocessing `v0.4.0rc2`)
  cannot be installed beside preprocessing `v0.4.0rc4`.

### What preprocessing rc3 and rc4 change for CellPatcher users
CellPatcher reads every file run through `RunInputs`, so the brick's new refusals reach
CellPatcher runs as `preprocessing_run_refused`, with the brick's reason; no CellPatcher code
changed for them (preprocessing `CHANGELOG.md` and `docs/migration-0.3-to-0.4.md` at `c6d8aff`):
- **Links** in the experiment and masks folders are followed only inside them: a link out of the
  folder is `link_outside_folder`, one file reached by two paths `linked_twice`, a loop
  `link_loop`. A tree of links that gathers images stored elsewhere must now hold its targets
  inside the experiment, for example in a hidden `.raw/` folder, which discovery skips
  (`docs/configuration_reference.md`, "Trees of links"). A link out added after the run is
  refused by `RunInputs` too.
- **OME-Zarr** images recorded by preprocessing `v0.4.0rc3` or earlier have no file inventory in
  their fingerprint: `RunInputs` refuses such runs. Run preprocessing again after upgrading.
  OME-NGFF 0.1 and 0.2 stores, and stores without `axes`, are `unreadable_ome_zarr`.
- **Named-axis copies**: conversion records of version 1 (`v0.4.0rc3` or earlier) are refused;
  convert again into a new folder.
- **Masks folder**: an experiment, named-axis copies or the output folder inside the masks folder
  is refused, also by `RunInputs.open` for a run recorded that way.
- `RunInputs.read_plane`/`read_mask` refuse a `z` or `t` outside the image (`IndexError`);
  CellPatcher only reads the planes the run recorded, so nothing changes for its runs.
- Pixel sizes: a header size without a length unit is unknown. CellPatcher reads no pixel size,
  so nothing changes for its patches.

### Tests
- The link-tree tests store their targets in the experiment's `.raw/` folder, and two new tests
  check that a link out of the experiment stops preprocessing and, added after the run, the
  CellPatcher file run (`tests/test_source_relative_path.py`).

### No silent rescale or channel repetition in the torch adapters (CP-4)

Owner decision of 2026-11-02 (the CP-3b review's question): the torch adapters' defaults change
before the final `v0.2.0`; `v0.2.0rc1` ships with the old ones, `v0.2.0rc2` with the new ones.

#### Breaking
- **`PatchTensorConfig.scale_policy` has no default.** `PatchTensorConfig()`, a config without
  `scale_policy`, `patch_array_to_tensor(..., config=None)` and `PatchTorchDataset`/
  `ExportedPatchTorchDataset` without `tensor_config` raise a `TypeError` naming the choices:
  `"none"` keeps the values; `"auto"` (deprecated) divides an integer patch by its dtype maximum.
  Before, the default `"auto"` turned a uint16 patch of 1000 into 0.0153. A required choice, not
  a `"none"` default: code written for the old default stops with an error instead of receiving
  values up to 65535 times larger without a word (contract §15).
- **`PatchTensorConfig.channel_policy` defaults to `"keep"`** (the channels as exported). Before,
  the default `"repeat_to_rgb"` repeated a single channel to three. A one-channel patch is now a
  `(1, H, W)` tensor; patches with 2 or more than 3 channels, refused by the old default, are kept.
- Each dataset item records the repetition beside the divisor: `channel_repeat` (3 when a single
  channel was repeated to three, else 1; `cellpatcher.torch_dataset.channel_repeat`), as
  `scale_divisor` (1.0 when unscaled) records a rescale.

**Migration.**
- Keep the values (recommended; normalize with `config.normalization`):
  `PatchTensorConfig(scale_policy="none")`. The PyTorch notebook (`cellpatcher.torch_session`)
  already uses it with `channel_policy="keep"`; nothing changes there.
- The old behaviour, exactly: `PatchTensorConfig(channel_policy="repeat_to_rgb",
  scale_policy="auto")`. `"auto"` still warns when it rescales (`ScalePolicyDeprecationWarning`,
  kept: it now marks the named, deprecated option, no longer a default) and is recorded per item.
- An RGB model on normalized patches: `PatchTensorConfig(channel_policy="repeat_to_rgb",
  scale_policy="none")`.

**Downstream calls (no other repository is changed here).** MorphoEmbed `main` `a8e88df`:
`src/morphoembed/provider_crops.py` already passes `channel_policy="keep"`, `scale_policy="none"`
(`TENSOR_CONFIG`), unaffected; its `ROADMAP.md` (lines 126-127) describes the old defaults.
MorphoFeature `main` `4e6970f`: documentation only (`AGENTS.md` line 247,
`docs/audits/pytorch-encoder-phenome-audit.md`), which already names `scale_policy="none"`; the
audit's PT08 row (line 121) still describes the old default RGB repetition.
MorphoRelate `ea19bb0`, fiberfeatures `362f1ba`, MorphoObjects `2080ff5`: no use.

#### Changed
- `docs/api_examples.md`, `docs/quick_start.md`: every `PatchTensorConfig` names its
  `scale_policy` (`"none"`), and the RGB examples their `channel_policy`; contract §3 and §15 and
  `docs/plan.md` §6.8 record the decision.

### LabConstrictor template sync (0.1.19)

No change to the package or the notebooks. Before the final `v0.2.0` (owner decision of
2026-11-02):
- The installers, release and notebook workflows and `.tools/` follow LabConstrictor template
  version 0.1.19, synced with the template's `.template_sync` migrations (later syncs come as the
  template's pull requests; `docs/developer_notes.md`, "LabConstrictor template"). For the
  installers built at `v0.2.0` this brings the template's TLS-resilient JupyterLab launcher
  (`launch_jupyter.py`), install checks that stop on a failed step, an NVIDIA-GPU requirements file
  (`requirements_gpu.txt`, the same packages as `requirements.txt` here), the inert LabConstrictor
  tools-bridge hooks and actions pinned by commit SHA in the template workflows.
- The installer copies the package to `<app>/src/cellpatcher/` (the template's fixed
  `bump_constructor.py`); `setup.py` reads `src/` only again (CP-3b's two-layout workaround is
  removed). The app's package is still installed with its dependencies and the `zarr` extra (and
  with build isolation, so pip can build the bricks from GitHub), and release candidates still get
  no installer.
- The template's weekly sync schedule is off: syncs are run by hand. The final `v0.2.0` installers
  get a manual install test on Windows, macOS and Linux before the release is announced
  (`docs/developer_notes.md`).
- CI: the workflow is `.github/workflows/cellpatcher_tests.yml` (was `tests.yml`; same jobs), with
  a new job running every test with `.[test,zarr,notebook]` and CPU `torch` 2.15.0: the torch tests
  and the PyTorch notebook's kernel run now run in CI, and the job fails if any test is skipped.
- `pyyaml` is added to the `test` extra (the installer test runs the template's
  `bump_constructor.py`).
- `docs/labconstrictor-upstream-proposals.md`: what CellPatcher had to change in template files,
  proposed for the template (not sent).

---
## [0.2.0rc1] - 2026-11-02

### Changed
- Version updated from 0.0.6 to 0.2.0rc1

**Commit Details:**
- Hash: [`3b420930`](https://github.com/CellMigrationLab/CellPatcher/commit/3b420930fccf9731836659ebbaf62b29f235146b)
- Author: guijacquemet
- Date: 2026-11-02 12:42:52 +0200
- Message: Merge pull request #71 from CellMigrationLab/claude/cp-3-notebook-docs-installers

CP-3: notebook, docs, installers and code standards for v0.2.0 (preprocessing v0.4.0rc2), with the independent review's fixes. v0.2.0rc1 is tagged after CP-3b.

---
## [0.2.0rc1] - The other notebooks, the normalization views, the installer layout (CP-3b)

The follow-ups the owner decided on 2026-11-02, before `v0.2.0rc1` is tagged.

### Changed
- **`CellPatcher_Strategy_Examples.ipynb` and `CellPatcher_Pytorch.ipynb` are rewritten for v0.2**
  with the main notebook's LabConstrictor treatment. They installed `main` with a `GITHUB_TOKEN`
  secret, worked on synthetic in-memory arrays rather than a preprocessing run, and computed in
  their cells (synthetic data, galleries, `pytest` and parity checks). Now:
  `# @title` cells only calling the package; the main notebook's Step 0 (Drive, the widget manager
  and the zarr extra only under `if "google.colab" in sys.modules:`, no magics, no `/content`
  outside it, the install pinned to `RELEASE_TAG` `v0.2.0rc1`); `current_version` `0.2.0rc1` and
  `notebook_name` as in `notebooks/notebook_latest_versions.yaml`; Colab and JupyterLab callouts;
  data on Google Drive on Colab.
  - **Strategy examples** (`cellpatcher.notebook_examples`): the main notebook's step 1 (the
    preprocessing run, read through `RunInputs`), then one page per strategy (cell, grid, random,
    whole FOV) with that strategy's settings and a button that previews the chosen image with it.
    It is the main notebook's preview, so it shows the patches the export gives; nothing is written.
  - **PyTorch** (`cellpatcher.notebook_torch`, `cellpatcher.torch_session.load_exported_batch`):
    the output folder of the main notebook's export is read with `ExportedPatchTorchDataset`, with
    the arrays' axes from `patches.csv` (`output_axes`), every channel and the values as exported
    (`channel_policy="keep"`, `scale_policy="none"`), and its first patches are shown as one batch
    (shape, type, range, images). Patches of different sizes are refused, never resized. The old
    notebook was a developer check that ran `pytest` from a clone; the torch tests run in the test
    suite instead.
- **The main notebook's normalization views are back**, computed in the package:
  - **Show parameters per group** (step 2, Normalization card): the offset and scale of every group
    and channel (and time point) of the run's table, before any patch, with the warnings of the
    settings; a group that cannot be normalized is shown in red
    (`cellpatcher.notebook_session.group_parameters_of_run`, which opens and checks the run as an
    export does and calls `cellpatcher.normalization.group_parameters`). They are the parameters
    the patches get (tested against an export).
  - **Before and after normalization** (step 3): with normalization, the preview also patches the
    image without it and shows the first four patches both ways, each beside its intensity
    histogram (`Preview.before_after`, `cellpatcher.normalization_review`: paired by `patch_id`,
    binned by the normalization brick's `compute_plane_histogram`; nothing is re-implemented).
- **Installer layout fixed.** This repository's copy of LabConstrictor's `bump_constructor.py`
  (older than the template's fix `a76be61`) copies the package to `src/cellpatcher/cellpatcher/`,
  where `setup.py` found no package: the installed app had no `cellpatcher`. `setup.py` now reads
  the package from there when it is laid out so, and from `src/` otherwise (the current template's
  layout); a test installs both layouts and imports `cellpatcher`. No template file is changed.
- A missing file a table names (`FileNotFoundError`) is shown as a red settings card, not a
  traceback.
- All three notebooks share one Step 0, checked by a test; each runs headless in a kernel in the
  tests (the PyTorch notebook when `torch` is installed). **No CI job has `torch` yet**: the
  PyTorch notebook's kernel run and the torch tests are skipped in CI; they were run locally with
  CPU `torch` 2.15.0 (see "Not yet").

### Fixed (independent review of CP-3b)
- **The torch adapters' default rescaling was silent.** `PatchTensorConfig(scale_policy="auto")`
  (the default) divides an integer patch by its dtype maximum. Its `DeprecationWarning` was raised
  inside the library, where Python's default filters hide it, so `ExportedPatchTorchDataset` and
  `PatchTorchDataset` rescaled without a word. The warning is now a
  `cellpatcher.torch_dataset.ScalePolicyDeprecationWarning` (a `DeprecationWarning`, so existing
  filters still match it) shown once per place under the default filters, naming the divisor, and
  every dataset item records it as `scale_divisor` (1.0 when the values are not rescaled). The
  default itself is unchanged (changing it needs an owner decision, contract §15).
- **The PyTorch notebook's batch** was converted to float32 without a check (an int32/uint32 value
  above 2^24 or a float64 value would have been rounded). The patches are now read in their
  exported type and converted only when float32 holds every value exactly, otherwise refused; the
  exported type is recorded (`TorchBatch.exported_dtype`) and shown.
- The before/after figure titled a patch without a label with the end of its `patch_id` (cut at a
  `/`); an identity is never parsed: it is now numbered.
- The test extra installs `pip` (`tests/test_installers.py` pip-installs both installer layouts;
  a venv made by `uv` has no pip), and the kernel tests put their IPC sockets in a short temporary
  folder (pytest's `tmp_path` can exceed macOS's 104-byte socket path limit).

---
## [0.2.0rc1] - Preprocessing v0.4.0rc2, unrecorded files refused, the v0.2 notebook (CP-3)

The first release candidate of v0.2.0, after CP-1 to CP-3 (see the sections below for CP-1,
CP-2a and CP-2b, all part of it).

### Changed
- CellPatcher requires `morphobricks-preprocessing` `v0.4.0rc2` (core and `zarr` extra; was
  `v0.4.0rc1`). Its normalization pin is unchanged (`v0.3.2`).
- **Files the preprocessing run did not record are refused, never left out.** Since rc2
  `RunInputs.open` refuses an experiment holding images or masks the run did not record (for
  example added after the run); CellPatcher reports it as `unrecorded_files`, naming the files.
  This closes the CP-2a known limitation (an added image was not patched and nothing said so).
  Run preprocessing again on the experiment as it is, or exclude the images there.
- A run with OME-Zarr images opened without the zarr package is refused (`zarr_extra_missing`,
  naming `cellpatcher[zarr]`): their label images cannot be checked, and none is skipped.
- A mask whose header puts X before Y is refused by the preprocessing run itself (rc2), and a
  run written by rc1 that recorded such a mask without axes is refused when it is opened
  (`preprocessing_run_refused`). CellPatcher's own refusal of such a record stays as a safety
  net.
- The preprocessing command CellPatcher gives (`no_preprocessing_run`) names rc2's `design`
  step: `check` now writes `experiment_design.csv`, and `run` stops until it is confirmed.
- **The notebook is rewritten for v0.2** (it was broken since CP-2b). It asks for the
  preprocessing run's output folder and, only for an experiment moved or copied since, where the
  experiment and masks folder are now; no axes, labels or mask source. Four steps: the run, the
  settings, a preview of one image (the file-run code, so the patches the export gives), and the
  export (one `patches.csv`, `images.csv`, `run_config.json`). It follows LabConstrictor's
  portability guide: `# @title` cells, Colab code (Drive, the widget manager, the zarr extra)
  only under `if "google.colab" in sys.modules:`, the install pinned to `v0.2.0rc1` (no
  `GITHUB_TOKEN`), Colab and JupyterLab callouts. Its code is in the package:
  `cellpatcher.notebook_session` (no widgets) and `cellpatcher.notebook_ui`/`notebook_form`.
- **Breaking:** in-memory `common.image_axes` with X before Y (`"XY"`, `"CXY"`, ...) is refused by
  `run_patching` and lazy delivery, as masks already were (design v0.4 §6: a canonical-only
  layout for in-memory arrays). Before, such an image was patched in the transposed frame: a
  12 x 20 array gave the whole-FOV patch `y1=20`, `x1=12`. Swap the spatial axes
  (`numpy.swapaxes`) and declare Y before X.
- `refuse_transposed_mask_axes` moved from `cellpatcher.io` to `cellpatcher.axes`;
  `file_runs._read_mask` is public as `read_run_mask`.
- Version 0.2.0rc1 (`setup.py`, `cellpatcher.__version__`, the notebook's `current_version`).
- Installer: `construct.yaml` lists every module again (it lacked the CP-1/CP-2 modules); a
  test keeps it complete. The release script refuses a pre-release version: release candidates
  are installed with pip or on Colab only, and the installers are built at the final release.
- Code standards (design v0.4 §9): `tools/check.py`, the shared `tools/code_rules.py` (SHA-256
  checked) and `tools/code_rules_baseline.json` (today's debt, which may only shrink, with a
  `# noqa` ratchet); Ruff 0.17.3 in the `test` extra, a CI rules job.

- In-memory X-before-Y axes are also refused by `scan_cell_patch_size`/`scan_cell_objects`
  (before, a square mask declared `XY` gave the transposed mask's sizes), by
  `CellSegmentationStrategy(mask_axes=...)`, and by `PatchTorchDataset` when it is built (before,
  only when an item was loaded, in a DataLoader worker).
- `tools/check.py` runs Ruff with `--ignore-noqa`: a `# noqa` comment silences no finding past
  the baseline.

### Not yet (follow-ups)
- **CP-3b, before the `v0.2.0rc1` tag** (owner decisions of 2026-11-02): done, see the CP-3b
  section above (the other two notebooks, the normalization views, the installer layout).
- **Before the final `v0.2.0` (not before `v0.2.0rc1`): one LabConstrictor template-sync PR**
  (owner decision of 2026-11-02): sync `.github`/`.tools` with the current template (fixing
  `bump_constructor.py`'s package layout upstream-style; `setup.py` reads both layouts until then),
  re-apply CellPatcher's CI rules job, extras matrix and the release-candidate refusal of
  `bump_version.py` (and propose them upstream), and **add a CPU-torch CI job**. Until then the
  PyTorch notebook's kernel run and the torch tests are skipped in CI and run locally only.
- **After preprocessing v0.4.0 is final:** the CellPatcher notebook will include the
  preprocessing steps through preprocessing's declared embedding API (`PreprocessingNotebook`,
  `notebook_style`), never a copy of its code. Until then, run the preprocessing notebook or
  command line first.

### Migration notes for the bricks (pin CellPatcher `v0.2.0rc1` with preprocessing `v0.4.0rc2`)
- **MorphoRelate** (`io/cellpatcher.py`): `check_image_axes` reads `common.image_axes` from
  `run_config.json`; a folder or tree run's version 2 file has none (its arrays' order is
  `preprocessing.layout.image`, and the run is `preprocessing.run`), so it reports "not checked".
  Take the axes from the preprocessing run (`RunInputs`) or `preprocessing.layout`.
  `read_patch_table` reads `run_config_version` 1 and 2 and refuses any other.
- **MorphoEmbed** (`provider_crops.py`): `PatchTorchDataset` takes arrays only; a path is a
  `TypeError` when the dataset is built (use `iter_run_patch_arrays` for a file run's patches).
  In-memory arrays must be declared Y before X.
- **fiberfeatures**: `data/experiment_001/reference/patch_config.json` holds
  `common.mask_source`/`mask_label_name` (at their defaults): `load_config` still reads it, but
  `CommonConfig(**common)` is a `TypeError`. Regenerate the reference with v0.2.0rc1 (both keys
  gone) or drop them before building a `CommonConfig`; the masks are the preprocessing run's,
  chosen with `matching.mask_type`.
- **Every brick:** run preprocessing v0.4 on the experiment; give CellPatcher
  `common.preprocessing_run`; files added after the run are refused (`unrecorded_files`).

## [Unreleased] - File-run removals and run_config.json version 2 (CP-2b)

### Changed
- `run_config.json` is version 2 (`run_config_version`). When a preprocessing run was read
  it has a `preprocessing` section: the run's folder (`run`), the SHA-256 of its
  `run_manifest.json` taken when the call opened it (`manifest_sha256`), and for a folder or
  tree run the array `layout` (`image`, `mask`) built from the run's recorded roles. A manifest
  that changes during the call (while it is opened, between two opens, or before
  `run_config.json` is written) is refused, and no `run_config.json` is left. A folder
  or tree run no longer records `common.image_axes`, `mask_axes` or its labels there (they are
  the run's, not settings), so its `run_config.json` loads back as a config a file run accepts.
  `load_config`, `read_patch_table` and the exported-patch readers refuse any version but 1 (no
  version: written before v0.2.0, or a plain config file) and 2.
- `validate_image_and_mask_folders(image_folder, mask_folder, *, preprocessing_run=, mask_type=)`
  returns the pairing the preprocessing run recorded (opened where the folders are now); it
  pairs nothing itself, and refuses without a run (`no_preprocessing_run`). It moved to
  `cellpatcher.file_runs` (still `cellpatcher.validate_image_and_mask_folders`).
- New `iter_run_patch_arrays(patches, config, *, experiment_root=, masks_root=)`: lazy
  delivery of a folder or tree run's patches, each plane read with `RunInputs.read_plane`
  (masks with `read_mask`) from the image the run recorded at the patch's
  `source_relative_path`, refusing another image or FOV key.
- `run_patching_pipeline` (and `run_patching_from_folders`) accept `mask_folder_path` in `grid`
  and `whole_fov` mode (owner decision of 2026-11-02): it says where the run's masks folder is
  now; those masks are checked there, never read. Before, it was refused.
- `normalization.experiment_root`/`masks_root` (owner decision of 2026-11-02): where the
  experiment and masks folder of a moved experiment are now, for `run_patching` at the `image`
  or `biological_repeat` scope. Folder and tree runs refuse them (their arguments say it).

### Removed (breaking)
- `patch_array`, `iter_patch_arrays` and `PatchTorchDataset` take arrays only: a file path is a
  `TypeError` naming `iter_run_patch_arrays` (`PatchTorchDataset` refuses it when it is built;
  before, CellPatcher read it with `common.image_axes` and its own header check).
- `images.csv` loses its last column `image_read_transposed` (always `false` or empty since
  preprocessing v0.4), and `ImageRecord` its field.
- `common.mask_source` and `common.mask_label_name`: `CommonConfig(mask_source=...)` is a
  `TypeError`; a config or `run_config.json` with their defaults still loads, one with another
  value is refused naming `matching.mask_type`.
- `cellpatcher.io`: `pair_masks`, `MaskPairing`, `read_image`, `conform_axes`,
  `read_ngff_mask`, `refuse_image_header_axes`, `refuse_mask_header_axes`,
  `refuse_header_axes`, `header_axes_disagreement`, `refuse_mask_channel_axis`,
  `source_relative_path`, `discover_folder_images` and `validate_image_and_mask_folders` (moved,
  above); `cellpatcher.planes`: `iter_file_planes`, `read_file_plane`; `cellpatcher.ids`:
  `object_set_from_label_path`; `cellpatcher.pipeline`: `check_source_identities`,
  `run_config_data` (now `cellpatcher.run_config_file`). `cached_statistics` moved from
  `cellpatcher.normalization` to `cellpatcher.run_open`.

### Known breakage until CP-3
- **CellPatcher's own notebook (`notebooks/CellPatcher/CellPatcher.ipynb`) does not work after
  this change.** Its import cell fails: it still imports `pair_masks`, `read_ngff_mask` and
  `cellpatcher.normalization.cached_statistics`, and it offers the removed settings. It is
  rewritten in CP-3, the next PR; no compatibility shim is added meanwhile (owner decision of
  2026-11-02). Use the Python API until then.
- Not in this change: CellPatcher does not yet call preprocessing's check for images added to
  the experiment after its run. It is wired in once preprocessing v0.4.0rc2 provides it.

### Downstream: for the brick migrations
- **MorphoRelate** (`io/cellpatcher.py`): `check_image_axes` reads `common.image_axes` from
  `run_config.json`; a folder or tree run's version 2 file has none, so it reports "not
  checked" (no error). Its migration should take the axes from the preprocessing run (or
  `preprocessing.layout`). `read_patch_table` now refuses an unknown `run_config_version`.
- **MorphoEmbed** (`provider_crops.py`): `PatchTorchDataset([image], ...)` is fine with an
  array; a path is now a `TypeError` when the dataset is built.
- **fiberfeatures**: `data/experiment_001/reference/patch_config.json` still holds
  `mask_source`/`mask_label_name` at their defaults. It loads with `load_config`, but
  `CommonConfig(**common)` on it is a `TypeError`; a regenerated reference loses both keys.

## [Unreleased] - File runs read through the preprocessing run (CP-2a)

### Changed
- **Breaking.** `run_patching_pipeline`, `run_patching_condition_repeat_tree` and
  `run_patching_from_folders` read files only through a clean preprocessing run (v0.4):
  `common.preprocessing_run`, its output folder, is required in every mode, normalization on or
  off (`no_preprocessing_run`, with the preprocessing command). The images patched are the
  run's, with their labels and `position_id` as it recorded them; images and masks are read
  with `RunInputs.read_plane`/`read_mask` in the roles it recorded, in one canonical layout per
  run (T, Z, C, then Y, X), recorded in `run_config.json` as `common.image_axes`/`mask_axes`
  (in its `preprocessing.layout` since CP-2b).
  (An image added to the experiment after the run was then not patched, and nothing said so; since
  preprocessing v0.4.0rc2 it is refused: see v0.2.0rc1 above.)
- The run is opened with the image folder/root and the masks folder given, so an experiment
  moved or copied since its run (times kept) is checked and read where it is now. A mask
  changed in a copy is refused (before, only the original was checked).
- For file runs, `common.image_axes`/`mask_axes` other than `"YX"`, `mask_source="ngff_labels"`,
  `mask_label_name`, and `condition`/`biological_repeat`/`technical_repeat` other than
  `"single"` are refused with a migration message. `matching.mask_type` chooses among the run's
  mask types (a label image's type is its name); `random` mode reads masks when a masks folder
  or `matching.mask_type` is given. `run_patching_pipeline` patches a run of one condition and
  biological repeat.
- The statistics cache is gone: a run is opened once per CellPatcher call and kept for that
  call only, so a mask or an unpatched image changed between two calls is refused.
- `load_plane_statistics`, `recorded_image_type` and `cached_statistics` take
  `experiment_root=`/`masks_root=`; they and `open_run` moved to `cellpatcher.run_open`
  (still importable from `cellpatcher.statistics`).

## [Unreleased] - The preprocessing run is read through RunInputs (CP-1, preprocessing v0.4.0rc1)

### Changed
- CellPatcher requires `morphobricks-preprocessing` `v0.4.0rc1` (also in the `zarr` extra; the
  tag reports version 0.3.4) and opens the run that wrote `plane_histograms.csv` with its
  `RunInputs` (design v0.4 §6). Refused now (`preprocessing_run_refused`), where before they
  warned or were read: a table without `run_manifest.json` beside it, any run before
  preprocessing v0.4 (manifest version 1, which was the only one read before), a table or
  design changed since the run, an image or mask of the run changed or missing, and an
  experiment moved since the run (until file runs, CP-2a).
- `normalization.plane_histograms`, `manifest` and `experiment_design` may only name the run's
  own files, unrenamed in its output folder (`not_the_run_output`); the `biological_repeat`
  scope refuses a run that recorded no design (`missing_experiment_design`). The warnings for a
  missing manifest and a missing design hash are gone.
- `common.image_axes`/`mask_axes` are checked with the brick's `review_axes`
  (`check_declared_axes` was removed in v0.4): a Y/X swap is refused (`axes_yx_swapped`) for
  images too, so nothing is read transposed and `image_read_transposed` is always `false`.
- Mask pairing: an image named like a mask of another image is refused
  (`image_named_as_mask`). In a mask folder run the types are the folder's: an OME-Zarr image's
  own label image is read only with `mask_source="ngff_labels"`, and a label image and a folder
  mask of one type for one image are `duplicate_mask`.
- `run_config.json`: `normalization_inputs` keeps its keys; `manifest_version` is `"2"`.
- Removed: `cellpatcher.normalization.run_inputs` (now `normalization_inputs`) and
  `cellpatcher.statistics.SUPPORTED_SCHEMA_VERSION`/`SUPPORTED_MANIFEST_VERSION`.

## [Unreleased] - Declared axes checked with the shared rule; Y and X swapped recorded

### Changed
- `common.image_axes` and `common.mask_axes` are checked against each TIFF file's header with the
  preprocessing brick's `check_declared_axes` (its contract §16, owner decision of 31 October
  2026); CellPatcher's own comparison is gone. In folder runs, tree runs and lazy delivery:
  - Y and X declared swapped relative to an image's header (`ZYX` declared `ZXY`; also a plain 2D
    TIFF declared `XY`) are still accepted, and the image is read transposed, as before; now it
    warns, naming the images, and `images.csv` records it in the new last column
    `image_read_transposed` (`true`/`false`; empty for in-memory arrays and OME-Zarr images).
  - Y and X declared swapped for a **mask** file are now refused (they were accepted, but the
    mask was read as stored: CellPatcher takes a label plane's dimensions as Y and X in their
    stored order, so on a square image the mask was silently misaligned). The refusal says how
    to fix the masks: save each one with Y before X (its last two axes swapped, e.g.
    `numpy.swapaxes(mask, -1, -2)`), then declare those axes. Reading masks transposed is planned
    for a later version.
  - For the same reason, any `common.mask_axes` with X before Y (`XY`, `ZXY`) is refused, with
    the same advice, also for in-memory masks (`run_patching(masks=...)`, lazy delivery) and
    OME-Zarr labels, and for a mask file whose header itself names X before Y. Before, an
    in-memory mask declared `XY` was read as stored (Y, X): with `image_axes='XY'` the patches
    missed their objects without a word.
  - With a CSV normalization scope (`image`, `biological_repeat`), a Y/X swap the preprocessing
    run did not declare too is refused by the preprocessing brick's `check_sources`
    (`axis_mapping_mismatch`), as before: the statistics were computed with the other roles.
  - A plain TIFF without axis metadata (a 2D page or a plain stack of pages) is now checked too:
    a declaration with another number of axes (`ZYX` for a 2D page, `TZYX` for a 3-page stack)
    is refused before any pixel is read; any order of its open axes is accepted (a plain `QYX`
    stack declared `YXC` or `CYX`), as before.
  - A file whose header cannot be read is refused at this check, naming it, where before it
    failed later when read.
  - Refusals carry the preprocessing brick's message (`The axes declared for a.tif ('TYX') do not
    fit the axes in its header ('ZYX'): ...`) after `common.image_axes='TYX' does not fit the header
    of N image file(s):`.
- `cellpatcher.io.header_axes_disagreement` returns `(message or None, read transposed)`;
  `refuse_image_header_axes` returns the images read transposed.

## [Unreleased] - The experiment design is read with the shared reader

### Changed
- With `normalization.scope='biological_repeat'`, `experiment_design.csv` is read with the
  preprocessing brick's `read_confirmed_design` (its contract §16), the one reader every brick
  uses; CellPatcher's own reading is gone. The file must be as the preprocessing brick writes
  it. Refused now (`unreadable_experiment_design`, naming the line and column), where before
  they were accepted: a byte-order mark (a file saved by a spreadsheet program), columns in
  another order, a blank line, a row with an extra value, a value with leading or trailing
  spaces, `control`/`confirmed` other than `true`/`false` (`yes`, `1`, `TRUE`), a table without
  rows, and condition or biological-repeat labels that are NA-like or differ only in case.
  Missing, unconfirmed, conflicting and changed designs are
  refused as before (same issue codes); the missing-design message comes from the
  preprocessing brick and still says to give the file in `normalization.experiment_design`.
- `cellpatcher.normalization.load_experiment_design` returns the preprocessing brick's
  `ConfirmedDesign` (same `path`, `sha256` and `repeat_groups`, now read-only);
  `cellpatcher.normalization.ExperimentDesignInput` is removed.

## [Unreleased] - read_patch_table checks the table's structure

### Changed
- `cellpatcher.read_patch_table` checks a `patches.csv`'s CSV structure before reading any value,
  and refuses (`PatchTableError`), naming the line or column:
  - a row with fewer cells than the header has columns (before, the missing cells were read as
    empty, so an optional field became None);
  - an unclosed quote: at the end of the table (before, the cell was read with a line break in
    it), or one that swallows the following lines into one cell (before, those rows were lost
    without a message); CellPatcher never writes a cell holding a line break;
  - a column name with leading or trailing whitespace (before, refused as a column CellPatcher
    does not write), and a repeated column name, now with its column positions.
  Blank lines are still skipped.

## [Unreleased] - Dependencies: preprocessing v0.3.4

### Changed
- CellPatcher requires `morphobricks-preprocessing` `v0.3.4` (also in the `zarr` extra) and still
  declares `morphobricks-normalization` `v0.3.2`, the tag preprocessing `v0.3.4` pins (owner
  decision D-h; `tests/test_dependency_pins.py` checks that the two pins agree).
- With `normalization.scope='biological_repeat'`, an `experiment_design.csv` whose
  `repeat_group` is empty, `NA`-like (`NA`, `nan`, `none`, `null`, `n/a`, `<NA>`, any case),
  has leading or trailing spaces or is spelled with different case in different rows, or whose
  `confirmed_on` is not empty or a `YYYY-MM-DD` date, is now refused naming the line and column
  (`unreadable_experiment_design`; preprocessing v0.3.4, owner decision of 31 October 2026).

## [Unreleased] - Legacy functions and options removed (D86, CP-2/CP-5/CP-6)

### Removed (breaking)
- The former image/mask matching: `find_candidate_matches`, `filter_shared_matches`,
  `select_requested_masks`, `LEGACY_MATCHING_DEFAULTS` and `cellpatcher.io.image_stem`. Images
  and masks are paired by `cellpatcher.io.pair_masks` (the preprocessing brick's `find_masks`);
  the image name is `morphobricks_preprocessing.discovery.position_id`.
- The matching options `strategy`, `mask_suffixes`, `case_sensitive` and
  `ignore_unrequested_masks`, until now accepted at their old defaults with a warning: in
  `MatchConfig`, a `run_config.json` and as arguments of `validate_image_and_mask_folders`,
  `run_patching_pipeline`, `run_patching_condition_repeat_tree` and `run_patching_from_folders`
  they are refused by name, saying to use `matching.mask_type`. An old `run_config.json` holding
  them fails until they are deleted from its `matching` section.
- Per-image normalization: `percentile_normalize`, `minmax_normalize` and the
  `normalize=`/`percentile=` arguments of `prepare_image_for_patching`,
  `iter_image_planes_for_patching` and `iter_cell_planes_for_patching`. Use
  `config.normalization`.
- `cellpatcher.require_preprocessing()`: import `morphobricks_preprocessing` directly (a core
  dependency).
- `cellpatcher.ids.object_set_from_mask_file`, which nothing called (the object set of a mask
  file is its mask type from the preprocessing brick's pairing).

## [Unreleased] - Shared MorphoBricks rules for labels, identity and sources (D86)

### Changed
- Labels, `position_id` and the condition/repeat labels follow the preprocessing brick's
  identity rules (owner decision D-e), as every brick does: text with leading or trailing spaces
  and names tables read as missing (`NA`, `nan`, `none`, `null`, `n/a`, `<NA>`, empty; any case)
  are refused, where before only empty text was. Names of one level that differ only in case
  are refused in the whole run (`A` and `a` as technical repeats; `Img` and `img` in one
  technical repeat, even as different time points).
- Plane indices in `image_metadata` (`t`, `z`, `c`) must be integers: text such as `"1"` is
  refused (it was read as 1).
- Masks are checked with the preprocessing brick's `check_labels` (owner decision D-b): labels
  from 0 to 2,147,483,647, as before; a float mask is now refused even when it holds only 0.0
  and 1.0 (it was treated as a binary mask): save the mask as integers. Messages changed.
- With a `run_manifest.json`, `statistics.check_images` uses the preprocessing brick's
  `check_sources`: an image that no longer exists is reported (`images_missing`), a recorded
  `position_id` that its name does not give is refused (`identity_differs`), an OME-Zarr image
  is compared by its files' total size and newest time, and its axes are now checked against
  the run's roles too (they were skipped).
- `SINGLE_CONDITION_LABEL`, `SINGLE_BIOLOGICAL_REPEAT_LABEL`, `SINGLE_REPEAT_LABEL` and
  `SINGLE_TECHNICAL_REPEAT_LABEL` are the normalization brick's `SINGLE` (same value).

## [Unreleased] - Patch rectangle and region-mask checks for other bricks (D86, C3)

### Added
- `cellpatcher.check_patch_bounds(bounds, shape)` and `cellpatcher.check_region_mask(mask, shape)`:
  the checks the feature bricks made on the patches MorphoFeature hands them, in one place.
  Bounds `(y0, y1, x0, x1)` must be four integers (floats such as `4.0` are refused, never
  converted), a non-empty rectangle, inside the plane; a region mask must be an integer or
  boolean array of the plane's shape (`cellpatcher.PatchBoundsError`).

## [Unreleased] - Reading patches.csv back (D86, C2)

### Added
- `cellpatcher.read_patch_table(csv_path)` reads a `patches.csv` back as `PatchRegion` objects
  with its `run_config.json`: the typed inverse of `save_metadata_csv`, for the bricks that
  parsed the table themselves (MorphoRelate, fiberfeatures). Integers from integer text only,
  labels and ids as text, `mask_fraction_<name>` and normalization parameter columns read back;
  every problem is listed with its line (`cellpatcher.PatchTableError`). A column CellPatcher
  does not write and a repeated `patch_id` are refused.

## [Unreleased] - Object bounding boxes for other bricks (D86, C1)

### Added
- `cellpatcher.object_sides(labels)` (label -> bounding-box side of every object that does not
  touch the image border), `cellpatcher.border_labels(labels)` and `cellpatcher.object_boxes`
  (every object's area and box), computed in one pass over a 2D instance mask. MorphoFeature
  and MorphoEmbed kept copies of the first two; labels are checked with the preprocessing
  brick's `check_labels` (int32, float masks refused).

### Changed
- `scan_cell_objects` and `scan_cell_patch_size` use `object_boxes` instead of one pass over
  the mask per object: identical records, faster on masks with many objects (a 2048 x 2048
  mask with 1,269 objects: 13.9 s before, 0.8 s after, same records).

## [Unreleased] - Dependencies: preprocessing v0.3.3, normalization declared (D86)

### Changed
- CellPatcher requires `morphobricks-preprocessing` `v0.3.3` and declares
  `morphobricks-normalization` `v0.3.2`, the tag preprocessing `v0.3.3` pins (owner decision
  D-h; a test checks that the two pins agree). Preprocessing `v0.3.3` refuses folder and image
  names with leading or trailing spaces, or named `NA`, `nan`, `none`, `null`, `n/a` or `<NA>`
  (any case), and names of one level that differ only in case anywhere in the experiment.
- The `preprocessing` extra is now called `zarr`: install OME-Zarr support with
  `pip install "cellpatcher[zarr]"`. The preprocessing brick has been a core dependency since
  issue #45, so normalization needs no extra.

### Deprecated
- `cellpatcher.require_preprocessing()` warns: import `morphobricks_preprocessing` directly
  (removed by the v0.1.1 entry above).

## [Unreleased] - Image/mask pairing of the preprocessing brick (issue #45)

### Changed
- Images and masks are paired with the MorphoBricks preprocessing brick's rule
  (`morphobricks_preprocessing.find_masks`, through `cellpatcher.io.pair_masks`), so every brick
  pairs the same files: a mask is a TIFF file `<image>_<mask type>.tif` or
  `<mask type>/<condition>/.../<image>.tif` in the masks folder. The whole tree is paired at
  once.
- Notebook, **Advanced: mask type** replaces *Advanced: image ↔ mask filename matching*: enter
  the mask type to use when the masks folder holds several (`cells`, `nuclei`, ...); leave it
  empty when it holds one. The match strategy, suffix list and case options are gone.
- Masks named exactly like their image (`masks/.../img1.tif`), masks that are not TIFF files,
  and mask names that could belong to two images are refused; masks of any type
  (`img1_cells.tif`) and the `<mask type>/` folder layout now pair.
- Images are found with the preprocessing brick's `discover_experiment`
  (`cellpatcher.io.discover_images`), so every brick reads the same images under the same labels:
  TIFF files and OME-Zarr folders only. PNG, JPEG, BMP, GIF, NumPy and microscope-format
  images (`.czi`, `.nd2`, `.lif`, ...) are refused with their names (convert them to TIFF or
  OME-Zarr), never skipped; before, a `.czi` file was silently left out. A folder holding both images and subfolders
  is refused in folder runs too; so are a fourth folder level, folder names that differ only in
  case and a misused `single` folder. Empty folders are left out with a warning.
- CellPatcher requires `morphobricks-preprocessing` `v0.3.2` (core dependency and
  `preprocessing` extra; it brings `morphobricks-normalization` `v0.3.2`). Its discovery
  reports a folder of images and subfolders as an error (`tiff_outside_leaf`). `find_masks`'
  header checks are refused for the mask type used (unreadable, not 2D apart from named Z/T
  axes, another Y/X size than the image, non-integer pixels, different planes between masks of
  that type) and ignored for the other types.
- Mask files with a channel (C) axis, or saved without axis metadata, are refused; no axis is
  guessed, and *Mask axes* with a `C` is refused for mask files (it used to read a mask's other
  axes as label channels, with *Mask channel*). Save each label channel as its own mask type,
  for example `<image>_cells.tif` and `<image>_nuclei.tif`, and save a Z or T stack with its
  Z/T axes named (ImageJ hyperstack or OME-TIFF).

## [Unreleased] - Channel selection for single-channel patches (follow-up C5)

### Added
- `extraction.split_channels` also accepts a list of channel indices (for example `[1]`): one
  single-channel patch and `patches.csv` row per selected channel of each region, in channel
  order. `True` (every channel) and `False` (one multichannel patch) are unchanged. An index
  the images do not have stops the run before any patch is made or written, naming the image's
  channel count. A selected channel keeps its normalization parameters (only its
  `Normalization_Offset_C<i>`/`Normalization_Scale_C<i>` pair is filled).
- Notebook, **Channels**: with **Split channels**, one checkbox per channel (`C0`, `C1`, ...,
  with the channel names an OME-TIFF or OME-Zarr header records). All ticked gives every
  channel, as before; ticking some gives only those.
- `cellpatcher.io.channel_names(path)`: the channel names an OME-TIFF or OME-Zarr image
  records, read from its header (`()` when unknown).

## [Unreleased] - Notebook: image type and pooling (follow-up C4)

### Added
- Normalization step: **Pool conditions** ("Every pixel counts once" or "Every condition weighs
  the same", `normalization.pooling`), shown only for the biological-repeat scope.
- Normalization step: **Image type** (`normalization.image_type`, fluorescence or RGB colour).
  When the preprocessing `run_manifest.json` records the image type, it is set from it and
  locked; otherwise you choose it. For RGB only the percentile method is offered, and
  **Split channels** is refused.
- `cellpatcher.statistics.recorded_image_type(plane_histograms, manifest=None)`: the image type
  a preprocessing manifest records (None without one), read without loading the table.

## [Unreleased] - RGB images (follow-up C3)

### Added
- `normalization.image_type`: `"fluorescence"` (default, unchanged behaviour) or `"rgb"`
  (normalization brick decisions N33, N34). RGB images are normalized with StarDist's
  percentile method, one offset and scale from the R, G and B pixels together, at every scope;
  the result equals `csbdeep.utils.normalize(x, 1, 99.8, axis=(0, 1, 2))` at the patch scope.
  `patches.csv` writes the shared value for `C0`, `C1` and `C2`, and the method as
  `rgb percentile 1-99.8`. An RGB patch without spread becomes zeros and is kept.
- With a preprocessing manifest that records the image type, a different
  `normalization.image_type` stops the run before any image is read (`image_type_differs`).
- `"rgb"` with a method other than `"percentile"`, with `extraction.split_channels=True`, or
  with images that are not three 8- or 16-bit channels is refused.

## [Unreleased] - preprocessing v0.3.0: tables of schema version 4

### Changed
- The `preprocessing` extra installs `morphobricks-preprocessing` at its tag `v0.3.0`, which
  brings `morphobricks-normalization` `v0.3.1` (MorphoFeature decision D79: one preprocessing
  tag per brick).
- `plane_histograms.csv` schema version 4 is read: each channel also has its underflow and
  overflow, which the preprocessing brick writes with its robust histogram range (its
  follow-up P6). The normalization brick's pooling and fitting use them, so a hot pixel no
  longer squeezes a float plane into a few bins when the table was written with that range.
  Tables of schema version 3 or earlier are refused, asking to run the preprocessing brick
  again; normalization parameters from a version-3 table and a version-4 table of the default
  range are the same.

## [Unreleased] - BREAKING: three normalization scopes (follow-up C2)

### Changed (breaking)
- **Scopes.** `normalization.scope` is `"biological_repeat"`, `"image"` (default) or `"patch"`
  (normalization brick decisions N29, N30). `"condition"` and `"technical_repeat"` are refused,
  with a message naming the three scopes; raw patches exported with them still normalize on
  load.
- **`biological_repeat`** now pools one repeat group across all conditions, technical repeats
  merged, as paired in the preprocessing brick's `experiment_design.csv`, instead of one group
  per condition and repeat. It keeps the differences between conditions and removes those
  between repeats. `normalization_group` is the repeat group label (was
  `<condition>/<biological_repeat>`).

  | Images | Old groups | New group |
  |---|---|---|
  | `control/2026_01_01/*`, `treated/2026_01_01/*` | `control/2026_01_01`, `treated/2026_01_01` | `2026_01_01` |

### Added
- `normalization.experiment_design` (path of `experiment_design.csv`; default: next to
  `plane_histograms.csv`). With `biological_repeat`, a missing file, an unconfirmed repeat
  group, a file changed since preprocessing or an image not in the file stops the run before
  any image is read.
- `normalization.pooling`: `"pixels"` (default) or `"conditions"` (each condition weighs the
  same), for `biological_repeat` (N32).
- `run_config.json`: `experiment_design_file` and `experiment_design_sha256` in
  `normalization_inputs`, and `normalization_settings` for every scope.
- The normalization brick's warnings: what the `biological_repeat` scope keeps and removes,
  and repeat groups without images from some condition.

## [Unreleased] - BREAKING: per-channel normalization columns (follow-up C1)

### Changed (breaking)
- **`patches.csv` parameter columns.** `normalization_offset` and `normalization_scale`
  (`;`-separated, one value per channel) are replaced by one `Normalization_Offset_C<i>` and
  `Normalization_Scale_C<i>` pair per channel, right after `normalization_exact` and grouped
  by channel (normalization brick decisions N41, N42). A split-channel patch fills only its
  own channel's pair. Values are unchanged.

  | Old | New |
  |---|---|
  | `normalization_offset` = `1.5;2.0` | `Normalization_Offset_C0` = `1.5`, `Normalization_Offset_C1` = `2.0` |
  | `normalization_scale` = `3.0;4.0` | `Normalization_Scale_C0` = `3.0`, `Normalization_Scale_C1` = `4.0` |
  | split channel 1: `normalization_offset` = `2.0` | `Normalization_Offset_C1` = `2.0`, `C0` pair blank |

- **`PatchRegion.normalization_parameters`** holds the normalization brick's `Parameters`
  (`offset`, `scale`, `channels`). `PatchRegion.normalization_offset`/`normalization_scale`
  are deprecated read-only properties giving the old `;`-separated text.
- With normalization, images with different numbers of channels are refused (N43).

### Added
- `run_config.json` records the brick's `NormalizationSettings.to_dict()` as
  `normalization_settings` for the image and patch scopes.

### Unchanged
- Parameters and normalized arrays: fitting now goes through the brick's `fit` and
  `Parameters.apply`, with the same numbers. `normalization.clip` is still applied by
  CellPatcher before masking and resizing.
- Raw patches exported earlier still normalize on load: their `;`-separated columns are read
  (N47).

## [Unreleased] - BREAKING: run-independent patch identity and instance-label masks

### Changed: preprocessing tables of schema version 3
- The `preprocessing` extra installs `morphobricks-preprocessing` at its tag `v0.2.0`, which
  brings `morphobricks-normalization` `v0.2.0`; there is no separate normalization pin
  (MorphoFeature decision D79: every brick pins the same preprocessing tag).
- `plane_histograms.csv` schema version 3 is read; schema version 2 tables are refused
  ("run the preprocessing brick again"). A row is an XYC plane holding every channel, so
  `plane_id` is `<path>::z=<z>,t=<t>` (no `c`), and a channel is found inside its row.
- `check_planes` returns `cellpatcher.statistics.ChannelRecord` (one channel of a row: its
  `histogram`, labels, `z`, `t`, `c`, `group_key`) instead of a schema-2 `PlaneRecord`.
  Plane messages name `<plane_id> c=<c>`. Normalization parameters are unchanged: each
  channel's histogram is the one schema version 2 stored.

Owner decisions D44, D45 and D47 (2026-10-26), and the owner's follow-up answers of the same day
(unnamed images refused, random mode seeded per FOV, multi-series TIFFs refused). Details: "Patch identity" in
`docs/configuration_reference.md`; code in `src/cellpatcher/ids.py`.

### Changed (breaking)
- **`patch_id` format (D44).** Built from the FOV identity and the patch's own coordinates,
  never from run order, file-list position or the number of files:
  `position_id "/" [object_set "/"] ["t"NNNN "/"] ["z"NNN "/"] ["c"N "/"] token`.
  Exported file names follow (`sanitize_filename(patch_id)`, `/` becomes `_`).

  | Case | Old `patch_id` | New `patch_id` |
  |---|---|---|
  | cell | `image_0000_cell_00042` | `<position_id>/<object_set>/label42` |
  | grid | `image_0000_grid_00003` | `<position_id>/grid-y<y0>-x<x0>-h<h>-w<w>` |
  | random | `image_0000_random_00007` | `<position_id>/random-y<y0>-x<x0>-h<h>-w<w>` (`-n<k>` for a repeated draw) |
  | whole_fov | `image_0000_whole_fov_0` | `<position_id>/whole_fov` |
  | split planes | `..._t001_z002` suffix | `t0001/z002` levels before the token |
  | split channels | `..._c1` suffix | `c1` level before the token |
  | strategy classes alone | `<image_id>_cell_00042`, ... | the token only (`label42`, ...) |

  Example: `image_0002_cell_00007_t003_c1` (third file of a run) becomes
  `ctrl/2026_01_01/B02/fov1/nuclei/t0003/c1/label7` wherever `fov1.tif` is in the run.
- **`position_id` always filled (D45).** Supplied via `image_metadata`, else
  `<condition>/<biological_repeat>/<technical_repeat>/<file stem>` (one file is one position).
  Previously only filled with `split_channels` (where an image without file name got
  `image_<index>`), and empty otherwise, also in `images.csv`.
- **Unnamed in-memory images are refused.** `run_patching` on an image with neither
  `image_metadata[i]["position_id"]` nor `image_metadata[i]["image_file"]` raises `ValueError`
  naming the image's place in the run. Before, any array was accepted. Migration: pass
  `run_patching(images=..., image_metadata=[{"position_id": "<fov>"}, ...])`, one entry per image
  (plane metadata from the preprocessing helpers can be merged: `{**p.metadata, "position_id": ...}`).
- **Random mode is seeded per FOV.** Image *k* of a run (plane *k* with split planes) used to be
  sampled with `random.seed + k`, so its rectangles changed with the other files in the run. Each
  image (plane) is now sampled with a seed derived from `random.seed` and its identity: SHA-256 of
  `<position_id>|t=<t>|z=<z>|c=<c>` combined with the seed in `numpy.random.SeedSequence`. Same
  seed, same rectangles for the same image wherever it is in the run; the rectangles drawn for a
  given seed differ from those of earlier versions.
- **`CellConfig.binary_mask_policy` default `"connected_components"` → `"single_object"` (D47).**
  Integer masks are always instance labels used as given (a 0/1 integer mask is now one object,
  label 1, also with `"connected_components"`). A boolean (or 0.0/1.0 float) mask is refused
  unless `"connected_components"` is chosen, which warns and is recorded in `run_config.json`.
  Labels above the int32 maximum are refused instead of silently wrapping.
- Runs refuse duplicate `patch_id` values (e.g. two in-memory images with the same pixels and no
  `position_id`, or two images given one `position_id` without plane indices).

### Added

- `NormalizationConfig.clip` (default `None`): limits applied right after normalizing, before masking and resizing, in every delivery path (requested by MorphoEmbed so per-patch inputs are clipped before resizing, as its other scopes are).
- `object_set` `PatchRegion` field / last `patches.csv` column (cell mode), and
  `CommonConfig.object_set`. Precedence: `image_metadata["object_set"]`, `common.object_set`,
  the mask's own name in folder/tree runs (OME-NGFF label name, or the mask stem after the image
  stem, `img_cells.tif` → `cells`), else `"mask"`.

### Fixed
- A multi-image store (OME-Zarr plate or multi-position store, multi-series TIFF) read plane by
  plane was silently patched from its first image only; it is now refused, naming the store and
  its image count. A multi-series TIFF read whole (`z_policy`/`t_policy` `"keep"`, projections,
  or without the `preprocessing` extra; also any TIFF read by `read_array`, masks included) is
  refused the same way, naming the file and its series count.
- `extraction.apply_mask` with connected-component labels of a binary mask blanked every object
  but label 1; that combination is now refused.

---
## [0.0.6] - 2026-10-21

### Changed
- Version updated from 0.0.5 to 0.0.6

**Commit Details:**
- Hash: [`968c9670`](https://github.com/CellMigrationLab/CellPatcher/commit/968c96705949e3c8f753c4338693391ecb734a5f)
- Author: Iván Hidalgo
- Date: 2026-10-21 15:14:47 +0300
- Message: Merge pull request #24 from CellMigrationLab/feature/m5-notebook-normalization

Normalization, plane and OME-Zarr options in the notebook; user guide (Milestone 5)

---
## [0.0.5] - 2026-05-17

### Changed
- Version updated from 0.0.0 to 0.0.5

**Commit Details:**
- Hash: [`a28ef863`](https://github.com/guijacquemet/CellPatcher/commit/a28ef8637c516902a05d35d4ae2cbfea04e2ac00)
- Author: guijacquemet
- Date: 2026-05-17 20:16:11 +0300
- Message: Merge pull request #24 from guijacquemet/codex/fix-torch-testing-notebook-issues

Improve Colab Torch validation notebook: token installs, PYTHONPATH for tests, and robust skip handling

---
## [0.0.5] - 2026-05-17

### Changed
- Version updated from 0.0.0 to 0.0.5

**Commit Details:**
- Hash: [`a28ef863`](https://github.com/guijacquemet/CellPatcher/commit/a28ef8637c516902a05d35d4ae2cbfea04e2ac00)
- Author: guijacquemet
- Date: 2026-05-17 20:16:11 +0300
- Message: Merge pull request #24 from guijacquemet/codex/fix-torch-testing-notebook-issues

Improve Colab Torch validation notebook: token installs, PYTHONPATH for tests, and robust skip handling

---
## [0.0.4] - 2026-05-17

### Changed
- Version updated from 0.0.0 to 0.0.4

**Commit Details:**
- Hash: [`a28ef863`](https://github.com/guijacquemet/CellPatcher/commit/a28ef8637c516902a05d35d4ae2cbfea04e2ac00)
- Author: guijacquemet
- Date: 2026-05-17 20:16:11 +0300
- Message: Merge pull request #24 from guijacquemet/codex/fix-torch-testing-notebook-issues

Improve Colab Torch validation notebook: token installs, PYTHONPATH for tests, and robust skip handling

---
## [0.0.5] - 2026-05-17

### Changed
- Version updated from 0.0.0 to 0.0.5

**Commit Details:**
- Hash: [`a28ef863`](https://github.com/guijacquemet/CellPatcher/commit/a28ef8637c516902a05d35d4ae2cbfea04e2ac00)
- Author: guijacquemet
- Date: 2026-05-17 20:16:11 +0300
- Message: Merge pull request #24 from guijacquemet/codex/fix-torch-testing-notebook-issues

Improve Colab Torch validation notebook: token installs, PYTHONPATH for tests, and robust skip handling

---
## [0.0.1] - 2026-04-09

### Changed
- Version updated from 0.0.0 to 0.0.1

**Commit Details:**
- Hash: [`bd1c5f8f`](https://github.com/CellMigrationLab/CellPatcher/commit/bd1c5f8f8b82daf4c1218ab7c0242decd0e0b278)
- Author: Iván Hidalgo
- Date: 2026-04-09 19:21:59 +0300
- Message: Merge pull request #2 from CellMigrationLab/submission/IvanHCenalmor-202604091621

Upload/Update notebook CellPatcher.ipynb

---
