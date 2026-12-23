"""Patches that normalization discards, as records and as the warning that reports them (layer: pure).

At the patch scope a patch whose own pixels cannot be normalized is discarded, never kept unnormalized
(decision D8). A result lists each one as a :class:`DiscardedPatch`
(``PatchingResult.discarded``, issue #143), so a caller never reads the warning's text, which names
the first 20 only. The records are in memory only: no table or file holds them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cellpatcher.ids import assign_patch_ids
from cellpatcher.types import PatchRegion

NO_FINITE_PIXELS = "no_finite_pixels"
ZERO_INTENSITY_SPREAD = "zero_intensity_spread"
_SHOWN = 20


@dataclass(frozen=True)
class DiscardedPatch:
    """One patch that normalization discarded: which patch, which object, and why.

    ``patch_id`` is the name the patch would have had (without the channel of ``split_channels``: the
    whole patch is discarded, before it is split). ``object_set`` and ``label_id`` name its object, None
    outside cell mode. ``reason`` is :data:`NO_FINITE_PIXELS` or :data:`ZERO_INTENSITY_SPREAD`.
    """

    patch_id: str
    object_set: str | None
    label_id: int | None
    reason: str


def discard_records(patches: Sequence[PatchRegion], reasons: Mapping[int, str]) -> list[DiscardedPatch]:
    """Return the records of the *patches* that *reasons* names by ``id(patch)``, in their order.

    The patches must hold their identity (position, object set, planes). Repeated random draws of one
    rectangle have the same pixels, so they are discarded together and numbered as they would have been.
    """
    dropped = [patch for patch in patches if id(patch) in reasons]
    assign_patch_ids(dropped)
    return [DiscardedPatch(p.patch_id, p.object_set, p.label_id, reasons[id(p)]) for p in dropped]


def discard_message(lines: Sequence[str], region: str, method: str) -> str:
    """Return the text of the warning that reports the discarded patches, one line of *lines* each."""
    return (
        f"{len(lines)} patch(es) were discarded because they cannot be normalized from their own "
        f"pixels (patch_region={region!r}, method={method!r}):\n"
        + "\n".join(f"  - {line}" for line in lines[:_SHOWN]) + ("\n  ..." if len(lines) > _SHOWN else "")
        + "\nUse another method, patch_region or scope (for example scope='fov') to keep them."
    )
