- Cell mode normalized with `scope = "patch"` and `patch_region = "mask"` or `"bbox"` is several times
  faster on images with many cells: each object's pixels are found inside its patch, or from its
  bounding box, instead of by searching the whole image for every object. Results are unchanged.
