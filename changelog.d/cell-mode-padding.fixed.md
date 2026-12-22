- In cell mode, `extraction.pad_mode = "constant"` now fills a patch at the image edge with `constant_values` to its
  full `patch_size`; before, the setting had no effect there and the patch came back smaller, as with `"clip"`
  (issue #190). **Changes the output** of cell runs that set `"constant"` and have patches past an image edge: the array
  size, `output_height`/`output_width`, the `pad_*` columns, and with `output_size` the pixels, no longer stretched.
  The recorded rectangles (`y0` to `x1`, `requested_*`), the patches kept by the filters, the normalization
  parameters and every run with `"clip"` (the default) are unchanged.
