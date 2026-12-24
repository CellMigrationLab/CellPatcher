"""The settings that stood in ``[cell]`` until CellPatcher 0.11 and where each stands now (Spec ADR 0013).

The border choice ``keep_border_objects`` is shared by the entries of several bricks: it is in ``[common]``. The
choice of the cell mode's objects (``object_set``, ``mask_id``, ``binary_mask_policy``) says how a run on a folder
picks them: it is in ``[entry]``. The names of the keys did not change, and the other keys of ``[cell]`` stay. A
settings file, a mapping or a ``--set`` that still names one of them in ``[cell]`` is refused, and an earlier
output's record is read under today's names, by preprocessing's ``MovedSettings`` (:data:`OLD_SETTINGS`).
"""

from __future__ import annotations

from collections.abc import Mapping

from morphobricks_preprocessing import MovedSettings

ENTRY = "entry"
"""The section of the settings that say how to run on a folder (ADR 0013)."""
MOVED: Mapping[str, str] = {
    "cell.keep_border_objects": "common.keep_border_objects",
    "cell.mask_id": "entry.mask_id",
    "cell.object_set": "entry.object_set",
    "cell.binary_mask_policy": "entry.binary_mask_policy",
}
"""Each old ``cell.<key>`` and its new place."""
OLD_SETTINGS = MovedSettings(
    MOVED,
    hint="`cellpatcher settings -o FILE` writes a new file to fill.",
    kept=("cell",),
    # A grid, random or whole_fov output of 0.11 recorded no border setting: it had no effect there.
    unrecorded={"common.keep_border_objects": False},
)
