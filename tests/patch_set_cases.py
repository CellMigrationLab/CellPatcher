"""The planes and patch sets of the Spec ADR 0012 T4 and T5 goldens (tests/fixtures/adr0012).

Shared with the script that wrote ``before.json`` at MorphoFeature and CellPatcher ``main``; see that
folder's readme.md.
"""

import numpy as np

KEY = ("control", "rep1", "wellA", "p1")


def masks():
    rows, cols = np.indices((40, 48))
    cells = np.zeros((40, 48), dtype=np.int32)
    cells[10:14, 10:14], cells[25:29, 30:36], cells[0:3, 40:44] = 1, 2, 3  # 3 touches the edge
    big = cells.copy()
    big[30:38, 2:20] = 4  # interior, side 18
    tissue = (rows < 20).astype(np.uint8)
    empty = np.zeros((40, 48), dtype=np.uint8)
    out_of_range = np.zeros((40, 48), dtype=np.int64)
    out_of_range[5:8, 5:8] = 2**31
    border_only = np.zeros((40, 48), dtype=np.int32)
    border_only[0:4, 0:4] = 7
    return {"Cells": cells, "Big": big, "tissue": tissue, "empty": empty, "bad": out_of_range, "border": border_only}


# name -> (patch set fields, fraction masks, side override, t)
SETS = {
    "grid_full": ({"mode": "grid", "side": 16}, (), None, None),
    "grid_partial": ({"mode": "grid", "side": 16, "include_partial": True}, (), None, None),
    "grid_fractions": ({"mode": "grid", "side": 16}, ("tissue",), None, None),
    "random_position": ({"mode": "random", "side": 8, "n": 5, "seed": 3}, (), None, None),
    "random_plane": ({"mode": "random", "side": 8, "n": 5, "seed": 3, "seed_scope": "plane"}, (), None, 2),
    "random_mask_unset": (
        {"mode": "random", "side": 8, "n": 4, "seed": 1, "sampling_mask": "tissue"},
        ("tissue",),
        None,
        None,
    ),
    "random_mask_zero": (
        {"mode": "random", "side": 8, "n": 4, "seed": 1, "sampling_mask": "tissue", "min_mask_fraction": 0},
        ("tissue",),
        None,
        None,
    ),
    "random_mask_half": (
        {"mode": "random", "side": 8, "n": 4, "seed": 1, "sampling_mask": "tissue", "min_mask_fraction": 0.5},
        ("tissue",),
        None,
        None,
    ),
    "random_empty_region": (
        {"mode": "random", "side": 8, "n": 4, "seed": 1, "sampling_mask": "empty"},
        ("empty",),
        None,
        None,
    ),
    "random_empty_zero": (
        {"mode": "random", "side": 8, "n": 4, "seed": 1, "sampling_mask": "empty", "min_mask_fraction": 0},
        ("empty",),
        None,
        None,
    ),
    "random_exhausted": (
        {"mode": "random", "side": 30, "n": 4, "seed": 1, "sampling_mask": "tissue", "min_mask_fraction": 1},
        ("tissue",),
        None,
        None,
    ),
    "random_too_big": ({"mode": "random", "side": 60, "n": 4, "seed": 1}, (), None, None),
    "cell_numeric": ({"mode": "cell", "side": 9, "object_set": "Cells"}, (), None, None),
    "cell_fitted": ({"mode": "cell", "side": "fitted", "object_set": "Cells"}, (), 6, None),
    "cell_missing": ({"mode": "cell", "side": 9, "object_set": "Nuclei"}, (), None, None),
    "cell_out_of_range": ({"mode": "cell", "side": 9, "object_set": "bad"}, (), None, None),
    "whole": ({"mode": "whole_fov", "squares": True}, (), None, None),
}

# Crop extents: name -> (object set, plane mask names in order, with refusal?)
EXTENTS = {
    "interior_and_border": ("Cells", ["Cells", "Big"], False),
    "with_refusal": ("Cells", ["Cells", "bad", "Big"], True),
    "no_interior_object": ("Cells", ["border"], False),
}
