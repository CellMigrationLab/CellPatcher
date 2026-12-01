"""Write MorphoFeature main's patch-set cuts and crop extents (ADR 0012 T4, T5 "before")."""

import json
import sys

import numpy as np
from morphofeature import ChannelCatalogue, FovInput, FovKey, RequestError
from morphofeature.object_extent import fit_max_object_extent
from morphofeature.patch_sets import EmptyRegion, PatchSet, PlaneRefusal, cut_patch_set, object_mask_refusal

from patch_set_cases import EXTENTS, KEY, SETS, masks

out = {"cuts": {}, "extents": {}}
all_masks = masks()
for name, (fields, fractions, side, t) in SETS.items():
    present = {k: v for k, v in all_masks.items() if k != "Nuclei"}
    fov = FovInput(FovKey(*KEY), np.zeros((1, 40, 48)), ChannelCatalogue({"DNA": 0}), present, t=t)
    patch_set = PatchSet(name=name, **fields)
    try:
        cut = cut_patch_set(patch_set, fov, list(fractions), side)
        out["cuts"][name] = {k: [d.plain() for d in v] for k, v in cut.items()}
    except EmptyRegion as e:
        out["cuts"][name] = {"empty_region": str(e)}
    except PlaneRefusal as e:
        out["cuts"][name] = {"refused": e.reason}
for name, (object_set, plane_masks, with_refusal) in EXTENTS.items():
    planes = [
        FovInput(
            FovKey(*KEY[:3], f"p{i}"), np.zeros((1, 40, 48)), ChannelCatalogue({"DNA": 0}), {object_set: all_masks[m]}
        )
        for i, m in enumerate(plane_masks)
    ]
    try:
        out["extents"][name] = fit_max_object_extent(
            planes, [object_set], object_mask_refusal if with_refusal else None
        )[object_set]
    except RequestError as e:
        out["extents"][name] = {"error": str(e)}
json.dump(out, sys.stdout, sort_keys=True, indent=1)
