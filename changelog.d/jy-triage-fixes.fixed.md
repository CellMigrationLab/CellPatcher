- The notebook's parameters per group no longer say that random patches come from the whole image when a mask is named
  (`common.matching.mask_type` or a `random.min_mask_fraction` above 0). Only the notice was wrong: the export sampled
  inside the mask.
- `cellpatcher run` and `check` refuse `--set` with an earlier output folder as `ENTRY_SETTING_INVALID`, with what to
  do, instead of an error without a code; the example shown for a badly quoted `--set` names a mode that exists.
