# Spec ADR 0012 T4 and T5: "before"

`before.json` holds what MorphoFeature computed before the patch sets and the crop extent moved to
CellPatcher (Spec ADR 0012 FP3, FP4): every `PatchDescriptor.plain()` of `cut_patch_set` (or the
plane's layer-0 reason, or the empty region), and every `fit_max_object_extent` record, for the
planes and sets of `tests/patch_set_cases.py`. `tests/test_patch_sets.py` holds CellPatcher's
`cut_patch_set` and `max_object_extent` equal to it.

Written once with `write_before.py` (run with `tests/` on `PYTHONPATH` so it imports
`patch_set_cases` as `cases`) at:

| Repository | Commit |
|---|---|
| MorphoFeature | `92c50cdcbcf9c8139fad11c12c5216a27b929785` (`main`) |
| CellPatcher | `44c6970efe6c8bb315d8af51df74c2e8e60c0682` (`main`, v0.9.1 + ADR 0011) |
| morphobricks-preprocessing | `52029ff62553504facee8305c733d3d0944e1090` (`main`) |
| morphobricks-normalization | `28615028eb1415df4b82cb199935c35359c8d741` (`main`) |

The one intended difference: an object set without an interior object is now preprocessing's
`FIT_NO_OBJECT` (ADR 0012 refusals), where MorphoFeature raised its own `RequestError`.
