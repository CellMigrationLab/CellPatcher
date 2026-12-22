- **Random patches change for some runs (issue #162; owner decision of 2026-12-22).** Random mode in a file run
  (`run_folder`, `cellpatcher run`, the notebook) samples the whole image unless a mask is named: it samples inside a
  mask only when `common.matching.mask_type` is set or `random.min_mask_fraction` is above 0. Before, it sampled inside
  the masks whenever the preprocessing run had recorded a masks folder, and no setting turned that off. Affected runs
  (all with `mask_type` unset, and `min_mask_fraction` unset or 0):
  - an experiment with one mask type: patches were inside the mask, now they are drawn from the whole image (with
    `min_mask_fraction = 0` they were already the same patches, unless the mask is empty);
  - an image whose mask is empty: it had no patches, now it has;
  - an experiment with two mask types: the run was refused until one was named, now it samples the whole image.

  A random run on an experiment that has masks, with none named, now says so once ("This run has masks; random patches
  are drawn from the whole image. Set common.matching.mask_type to sample inside one."), in the run, in the check and in
  the notebook. To get the earlier patches back, set `common.matching.mask_type` to the mask type. Runs without masks,
  and runs that set `mask_type` or a fraction above 0, give the same patches as before. The settings help for `common.matching.mask_type`
  now says that "off" means no mask in random mode.
