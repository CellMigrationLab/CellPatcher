- The list of old setting names and its hints are gone (`cellpatcher.moved_settings`). A key of `[cell]` of v0.11.0 and
  earlier (`keep_border_objects`, `mask_id`, `object_set`, `binary_mask_policy`) is refused like any name that is no
  setting, with the known names (`ENTRY_SETTING_INVALID`), and so is an earlier output folder that records one: write a
  settings file with `cellpatcher settings -o FILE` and run again. `cellpatcher.entry.refuse_moved_changes` and
  `cellpatcher.settings.MovedSettingsError` are removed.
