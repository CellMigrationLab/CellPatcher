- `cellpatcher.check_patch_descriptors(name, descriptors, shape, *, error=PatchSetError)`: the one check of
  a patch set handed to a measuring brick, written from `PatchDescriptor`'s own rules. It names the first
  row refused: a missing field, a repeated `patch_id`, an unknown or mixed `mode`, a missing identity
  field, or bounds that are not the patch's on that plane. No output changes, and no brick calls it yet.
