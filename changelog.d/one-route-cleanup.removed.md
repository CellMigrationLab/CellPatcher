- `cellpatcher.run_open.recorded_image_type`: nothing called it, and it was not in the package's public list.
  `run_image_type(load_plane_statistics(plane_histograms).inputs)` gives the same answer, and the notebook uses
  `run_image_type`.
- **Breaking:** public names that nothing used are gone: `axes_dict`, `move_axes`, `mapping_to_axes` and `resize_patches`
  (call `resize_patch` for each patch), the method `PlaneStatistics.records_for_image` (filter `records` by
  `source_relative_path`), the property `PatchRegion.has_z` (test `z0 is not None`) and the field
  `ConditionRepeatFolder.mask_folder`, which was always None (`technical_repeat` is now its fourth field).
