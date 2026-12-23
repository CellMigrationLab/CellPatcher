- `PatchingResult.discarded` lists every patch that normalization discarded, with its `patch_id`, `object_set`,
  `label_id` and `reason` (`zero_intensity_spread` or `no_finite_pixels`), so a caller need not read the warning
  (#143). The warning, the kept patches and every file are unchanged.
