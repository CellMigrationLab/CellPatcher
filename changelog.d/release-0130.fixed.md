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
