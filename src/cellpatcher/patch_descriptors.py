"""The one check of the patches a measuring brick is handed: one patch set's descriptors on one plane.

The rules are :class:`~cellpatcher.PatchDescriptor`'s own (its fields, ``docs/advanced/api_examples.md``),
so the feature bricks call this instead of each keeping a copy (Spec topology plan, step 8). A
``patches.csv`` is checked by :func:`~cellpatcher.read_patch_table`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import MISSING, fields

import numpy as np

from cellpatcher.patch_checks import _integer_tuple, _is_integer, _plane_shape, check_patch_bounds
from cellpatcher.patch_sets import PatchDescriptor, PatchSetError

_REQUIRED = [item.name for item in fields(PatchDescriptor) if item.default is item.default_factory is MISSING]
_IDENTITY = {
    "grid": (),
    "random": (),
    "cell": ("object_set", "label_id"),
    "whole_fov": (),
    "whole_fov_square": ("parent_id",),
}
"""Mode of a descriptor -> the optional fields that mode always fills."""


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_row(name: str, row: object, shape: Sequence[int]) -> None:
    """Raise the first reason why ``row`` is not a descriptor of the set ``name`` on the plane."""
    if not isinstance(row, Mapping):
        raise PatchSetError(f"is a {type(row).__name__}, not a patch descriptor")
    missing = [field for field in _REQUIRED if field not in row]
    if missing:
        raise PatchSetError(f"lacks {missing}")
    if row["patch_set"] != name:
        raise PatchSetError(f"is of the set {row['patch_set']!r}")
    if not _is_text(row["patch_id"]):
        raise PatchSetError("patch_id must be non-empty text")
    mode = row["mode"]
    if not isinstance(mode, str) or mode not in _IDENTITY:
        raise PatchSetError(f"mode {mode!r} is not one of {list(_IDENTITY)}")
    for field in _IDENTITY[mode]:
        value = row.get(field)
        if not (_is_integer(value) and value > 0 if field == "label_id" else _is_text(value)):
            kind = "a positive integer" if field == "label_id" else "text"
            raise PatchSetError(f"mode {mode!r} needs its {field} ({kind}), got {value!r}")
    touches = row["patch_touches_image_border"]
    if not isinstance(touches, bool | np.bool_):
        raise PatchSetError(f"patch_touches_image_border must be true or false, got {touches!r}")
    bounds = check_patch_bounds(row["bounds"], shape, name="the patch")
    (y0, y1, x0, x1), (height, width) = _integer_tuple("requested_bounds", row["requested_bounds"], 4), shape
    clipped = (max(0, y0), min(height, y1), max(0, x0), min(width, x1))
    if clipped != bounds:
        raise PatchSetError(f"requested_bounds clipped to the {(height, width)} plane are {clipped}, not {bounds}")


def check_patch_descriptors(
    name: str,
    descriptors: Sequence[PatchDescriptor | Mapping[str, object]],
    shape: Sequence[int],
    *,
    error: type[Exception] = PatchSetError,
) -> None:
    """Refuse a patch set whose descriptors are not what CellPatcher cuts on a plane of ``shape``.

    Every row has the fields of :class:`~cellpatcher.PatchDescriptor` that have no default, is of the
    set ``name``, and has a ``patch_id`` no other row has, the one mode of the set, the identity that
    mode carries (``cell``: ``object_set`` and ``label_id``; ``whole_fov_square``: ``parent_id``),
    ``bounds`` that :func:`~cellpatcher.check_patch_bounds` accepts, and ``requested_bounds`` that give
    them when clipped to the plane. ``patch_touches_image_border`` is a boolean, its value not verified.
    Nothing is converted, renamed or filled in. Patches may overlap and differ in size, other fields
    are not checked, and no row at all is a set cut in an empty region (Spec ADR 0005 BM8).

    Parameters
    ----------
    name
        The patch set's name.
    descriptors
        Its patches, as :class:`~cellpatcher.PatchDescriptor` or as its ``plain()`` data.
    shape
        The ``(height, width)`` of the 2D plane they lie in: the whole plane, also for a call on a window.
    error
        The exception to raise, for a caller with its own.

    Raises
    ------
    PatchSetError
        (or ``error``) for a shape or descriptors that are not such, else the first row refused, by its
        index and ``patch_id``.
    """
    try:
        shape = _plane_shape(shape)
        if not isinstance(descriptors, Iterable):
            raise PatchSetError(f"the descriptors are a {type(descriptors).__name__}, not a sequence")
    except ValueError as problem:
        raise error(f"patch set {name!r}: {problem}") from problem
    first: dict[str, int] = {}
    mode = None
    for index, descriptor in enumerate(descriptors):
        row = vars(descriptor) if isinstance(descriptor, PatchDescriptor) else descriptor
        patch_id = row.get("patch_id") if isinstance(row, Mapping) else None
        try:
            _check_row(name, row, shape)
            if patch_id in first:
                raise PatchSetError(f"patch_id repeats patch {first[patch_id]}; every patch of a set has its own")
            mode = mode or row["mode"]
            if row["mode"] != mode:
                raise PatchSetError(f"mode {row['mode']!r} is not the {mode!r} of patch 0; a set has one mode")
        except (ValueError, TypeError) as problem:
            raise error(
                f"patch set {name!r}, patch {index} ({patch_id!r}): {problem}. Pass the set as CellPatcher "
                "cut it on this plane (cut_patch_set, each PatchDescriptor or its PatchDescriptor.plain())"
            ) from problem
        first[patch_id] = index
