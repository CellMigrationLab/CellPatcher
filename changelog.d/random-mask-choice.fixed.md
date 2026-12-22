- **Random patches change for some runs (issue #162).** Random mode in a file run (`run_folder`, `cellpatcher run`,
  the notebook) samples inside a mask only when `common.matching.mask_type` is set or `random.min_mask_fraction` is above 0.
  Before, it sampled inside the masks whenever the preprocessing run had recorded a masks folder, and no setting
  turned that off. Runs without masks, and runs with either setting, give the same patches as before. To keep
  the earlier patches of a run with neither, set `common.matching.mask_type` to its mask type.
