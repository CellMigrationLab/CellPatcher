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
