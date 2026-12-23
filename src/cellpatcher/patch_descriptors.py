"""The one check of the patches a measuring brick is handed: one patch set's descriptors on one plane.

The rules are :class:`~cellpatcher.PatchDescriptor`'s own (its fields, ``docs/advanced/api_examples.md``),
so the feature bricks call this instead of each keeping a copy (Spec topology plan, step 8). A
``patches.csv`` is checked by :func:`~cellpatcher.read_patch_table`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import MISSING, fields
from math import isfinite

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


def _is_boolean(value: object) -> bool:
    return isinstance(value, bool | np.bool_)


def _is_fraction(value: object) -> bool:
    number = _is_integer(value) or isinstance(value, float | np.floating)
    return number and isfinite(value) and 0 <= value <= 1


def _check_optional(row: Mapping[str, object]) -> None:
    """Raise when an optional field a caller reads as true/false or as a number is given as something else."""
    touches = row.get("object_touches_image_border")
    if touches is not None and not _is_boolean(touches):
        raise PatchSetError(f"object_touches_image_border must be true, false or None, got {touches!r}")
    fractions = row.get("mask_fractions")
    if fractions is None:
        return
    if not isinstance(fractions, Mapping):
        raise PatchSetError(f"mask_fractions must map mask names to numbers from 0 to 1, got {fractions!r}")
    wrong = {mask: value for mask, value in fractions.items() if not (_is_text(mask) and _is_fraction(value))}
    if wrong:
        raise PatchSetError(f"mask_fractions must map mask names to numbers from 0 to 1, got {wrong!r}")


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
    if "label_id" not in _IDENTITY[mode] and row.get("label_id") is not None:
        raise PatchSetError(f"mode {mode!r} has no objects, but the patch has the label_id {row['label_id']!r}")
    touches = row["patch_touches_image_border"]
    if not _is_boolean(touches):
        raise PatchSetError(f"patch_touches_image_border must be true or false, got {touches!r}")
    bounds = check_patch_bounds(row["bounds"], shape, name="the patch")
    (y0, y1, x0, x1), (height, width) = _integer_tuple("requested_bounds", row["requested_bounds"], 4), shape
    clipped = (max(0, y0), min(height, y1), max(0, x0), min(width, x1))
    if clipped != bounds:
        raise PatchSetError(f"requested_bounds clipped to the {(height, width)} plane are {clipped}, not {bounds}")
    at_edge = bounds[0] == 0 or bounds[1] == height or bounds[2] == 0 or bounds[3] == width
    if touches != at_edge:
        raise PatchSetError(
            f"patch_touches_image_border is {bool(touches)}, but bounds {bounds} on the {(height, width)} plane "
            f"give {at_edge}"
        )
    _check_optional(row)


def _check_unique(row: Mapping[str, object], names: Mapping[str, int], objects: Mapping[tuple, int]) -> None:
    """Raise when an earlier row has the patch name (whatever its case) or, in cell mode, the object of ``row``."""
    earlier = names.get(row["patch_id"].casefold())
    if earlier is not None:
        raise PatchSetError(f"patch_id repeats patch {earlier} (case ignored); every patch of a set has its own")
    if row["mode"] != "cell":
        return
    earlier = objects.get((row["object_set"], int(row["label_id"])))
    if earlier is not None:
        raise PatchSetError(
            f"object {row['label_id']} of {row['object_set']!r} is already patch {earlier}; a set has each object once"
        )


def check_patch_descriptors(
    name: str,
    descriptors: Sequence[PatchDescriptor | Mapping[str, object]],
    shape: Sequence[int],
    *,
    error: type[Exception] = PatchSetError,
) -> None:
    """Refuse a patch set whose descriptors are not what CellPatcher cuts on a plane of ``shape``.

    Every row has the fields of :class:`~cellpatcher.PatchDescriptor` that have no default, is of the
    set ``name``, and has a ``patch_id`` no other row has (also not in upper or lower case: their files would
    be one file on Windows and macOS), the one mode of the set, the identity that mode carries (``cell``:
    ``object_set`` and ``label_id``, each object once and in no other mode; ``whole_fov_square``: ``parent_id``),
    ``bounds`` that :func:`~cellpatcher.check_patch_bounds` accepts, and ``requested_bounds`` that give
    them when clipped to the plane. ``patch_touches_image_border`` is the boolean its ``bounds`` give.
    ``object_touches_image_border`` (a boolean) and ``mask_fractions`` (mask names to numbers from 0
    to 1) are checked when given and not None. Nothing is converted, renamed or filled in. Patches may
    overlap and differ in size, other fields are not checked, and an empty sequence is a set cut in an
    empty region (Spec ADR 0005 BM8); a mapping or text is not a sequence of patches, also when empty.

    Parameters
    ----------
    name
        The patch set's name: non-empty text.
    descriptors
        Its patches, as :class:`~cellpatcher.PatchDescriptor` or as its ``plain()`` data.
    shape
        The ``(height, width)`` of the 2D plane they lie in: the whole plane, also for a call on a window.
    error
        The exception to raise, for a caller with its own.

    Raises
    ------
    PatchSetError
        (or ``error``) for a name, a shape or descriptors that are not such, else the first row refused, by its
        index and ``patch_id``.
    """
    try:
        if not _is_text(name):
            raise PatchSetError("the set's name must be non-empty text")
        shape = _plane_shape(shape)
        if not isinstance(descriptors, Iterable) or isinstance(descriptors, Mapping | str | bytes):
            raise PatchSetError(f"the descriptors are a {type(descriptors).__name__}, not a sequence of patches")
    except ValueError as problem:
        raise error(f"patch set {name!r}: {problem}") from problem
    first: dict[str, int] = {}
    objects: dict[tuple[str, int], int] = {}
    mode = None
    for index, descriptor in enumerate(descriptors):
        row = vars(descriptor) if isinstance(descriptor, PatchDescriptor) else descriptor
        patch_id = row.get("patch_id") if isinstance(row, Mapping) else None
        try:
            _check_row(name, row, shape)
            _check_unique(row, first, objects)
            mode = mode or row["mode"]
            if row["mode"] != mode:
                raise PatchSetError(f"mode {row['mode']!r} is not the {mode!r} of patch 0; a set has one mode")
        except (ValueError, TypeError) as problem:
            raise error(
                f"patch set {name!r}, patch {index} ({patch_id!r}): {problem}. Pass the set as CellPatcher "
                "cut it on this plane (cut_patch_set, each PatchDescriptor or its PatchDescriptor.plain())"
            ) from problem
        first[patch_id.casefold()] = index
        if row["mode"] == "cell":
            objects[row["object_set"], int(row["label_id"])] = index
