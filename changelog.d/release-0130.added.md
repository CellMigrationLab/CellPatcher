- `cellpatcher.check_patch_descriptors(name, descriptors, shape)` checks a patch set that another program wrote, and
  names the first row it refuses and why.
- `PatchingResult.discarded` lists every patch that normalization discarded, with its `patch_id`, `object_set`, `label_id`
  and `reason` (`zero_intensity_spread` or `no_finite_pixels`).
- `run_config.json` records the CellPatcher that wrote it (`code.cellpatcher`: version, commit and verified identity).
- The notebooks' first cell warns when the installed CellPatcher is not the notebook's own version, and says what to do.
