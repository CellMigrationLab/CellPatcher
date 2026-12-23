- `check_patch_descriptors` also refuses a mapping or text as the descriptors (an empty list or tuple stays
  a set cut in an empty region), an empty name of the set, a `patch_touches_image_border` that is not what the
  patch's `bounds` give, an `object_touches_image_border` that is not a boolean, and `mask_fractions` that are
  not mask names to numbers from 0 to 1. It also refuses the same object twice in a set, a `label_id` in a
  mode without objects, and patch names that differ only in upper or lower case (#192). What CellPatcher cuts is unchanged.
