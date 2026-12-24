"""Bounding boxes of the objects of a 2D instance mask, computed in one pass.

The patch geometry other MorphoBricks bricks need from a mask (MorphoBricks
decision D86, API C1): each object's bounding-box side. MorphoFeature
(``object_extent.object_sides``) and MorphoEmbed (``provider_crop_scale``) kept
byte-for-byte copies of this; :func:`cellpatcher.scan_cell_objects` uses the
same boxes, so a patch size fitted downstream and CellPatcher's own scan agree.

Which objects touch the image border is preprocessing's ``border_labels``, the one border rule
(Spec ADR 0012 FP9): CellPatcher's own ``border_labels`` and its label check moved there in v0.10.0,
unchanged, and :func:`object_sides` and the cell scan call it. The masks are checked with
preprocessing's ``checked_labels`` (owner decision D-b): 2-D, not empty, whole-number labels from 0
(background) to the int32 maximum; a float mask is refused even when its values are whole numbers.

It labels nothing (Spec ADR 0005 BM2, BM6): a ``binary`` mask becomes objects only in a
described file run, through preprocessing's ``RunInputs.read_objects`` with the conversion the
resolver recorded. An ``instances`` mask is used as stored (decision D47: an ``instances`` mask
holding 0 and 1 is one object).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObjectBoxes:
    """The bounding box of every object of a mask, one entry per label in increasing order.

    Attributes
    ----------
    labels
        The non-zero labels, increasing.
    area
        Pixels per object.
    y_min, y_max, x_min, x_max
        The first and last row and column of each object (inclusive).
    shape
        The mask's ``(height, width)``.
    """

    labels: np.ndarray
    area: np.ndarray
    y_min: np.ndarray
    y_max: np.ndarray
    x_min: np.ndarray
    x_max: np.ndarray
    shape: tuple[int, int]

    @property
    def height(self) -> np.ndarray:
        """Bounding-box height of each object, in pixels."""
        return self.y_max - self.y_min + 1

    @property
    def width(self) -> np.ndarray:
        """Bounding-box width of each object, in pixels."""
        return self.x_max - self.x_min + 1

    @property
    def side(self) -> np.ndarray:
        """Bounding-box side (the larger of height and width) of each object, in pixels."""
        return np.maximum(self.height, self.width)

    @property
    def touches_border(self) -> np.ndarray:
        """Whether each object has a pixel on the first or last row or column."""
        height, width = self.shape
        return (self.y_min == 0) | (self.x_min == 0) | (self.y_max == height - 1) | (self.x_max == width - 1)


def _suits_label_index(mask: np.ndarray) -> bool:
    """Whether :func:`_indexed_boxes` is the faster way for the checked *mask*.

    It scans the whole mask and holds an entry per label number up to the largest, so it pays only
    with much foreground (at least 1/8 of the mask) and at least 64 foreground pixels per label
    number. The sort is better for an empty or nearly empty mask, many tiny objects, and very large
    or sparse label numbers. A boolean mask is sorted too: ``find_objects`` does not take one.
    """
    if mask.dtype.kind == "b":
        return False
    foreground = int(np.count_nonzero(mask))
    return foreground > 0 and foreground >= mask.size // 8 and int(mask.max()) <= foreground // 64


def _indexed_boxes(mask: np.ndarray) -> ObjectBoxes:
    """:func:`object_boxes` of a checked *mask* with foreground, indexed by label number: no sort."""
    from scipy.ndimage import find_objects

    counts = np.bincount(mask.ravel().astype(np.int64, copy=False))
    present = np.flatnonzero(counts[1:]) + 1
    slices = [found for found in find_objects(mask) if found is not None]
    bounds = np.array([(y.start, y.stop - 1, x.start, x.stop - 1) for y, x in slices], dtype=np.int64)
    y_min, y_max, x_min, x_max = bounds.T.copy()
    return ObjectBoxes(
        labels=present.astype(np.int64),
        area=counts[present].astype(np.int64),
        y_min=y_min,
        y_max=y_max,
        x_min=x_min,
        x_max=x_max,
        shape=(int(mask.shape[0]), int(mask.shape[1])),
    )


def _pixels_by_label(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the label, row and column of every non-zero pixel of *mask*, sorted by label."""
    rows, cols = np.nonzero(mask)
    values = mask[rows, cols].astype(np.int64)
    order = np.argsort(values, kind="stable")
    return values[order], rows[order], cols[order]


def object_boxes(labels, name: str = "the mask") -> ObjectBoxes:
    """Bounding boxes and areas of every object of a 2D instance mask.

    Parameters
    ----------
    labels
        2D integer (or boolean) instance mask; 0 is background.
    name
        How messages name the mask.

    Raises
    ------
    ValueError
        If the mask is not 2D, is empty, or its labels are not whole numbers
        from 0 to the int32 maximum (preprocessing ``checked_labels``).
    """
    from morphobricks_preprocessing import checked_labels

    mask = checked_labels(labels, name)
    if _suits_label_index(mask):
        return _indexed_boxes(mask)
    values, rows, cols = _pixels_by_label(mask)
    unique, starts = np.unique(values, return_index=True)
    if unique.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return ObjectBoxes(empty, empty, empty, empty, empty, empty, mask.shape)
    area = np.diff(np.append(starts, values.size))
    return ObjectBoxes(
        labels=unique,
        area=area.astype(np.int64),
        y_min=np.minimum.reduceat(rows, starts).astype(np.int64),
        y_max=np.maximum.reduceat(rows, starts).astype(np.int64),
        x_min=np.minimum.reduceat(cols, starts).astype(np.int64),
        x_max=np.maximum.reduceat(cols, starts).astype(np.int64),
        shape=(int(mask.shape[0]), int(mask.shape[1])),
    )


def box_slices(labels: np.ndarray) -> dict[int, tuple[slice, slice]]:
    """Return the ``(rows, columns)`` slices of every object's bounding box, by label.

    One pass over the mask for all its objects, for a caller that indexes a plane by each object's box.
    """
    boxes = object_boxes(labels)
    ends = zip(boxes.labels, boxes.y_min, boxes.y_max, boxes.x_min, boxes.x_max, strict=True)
    return {int(label): (slice(y0, y1 + 1), slice(x0, x1 + 1)) for label, y0, y1, x0, x1 in ends}


def kept_objects(
    boxes: ObjectBoxes,
    border: frozenset[int] | set[int],
    *,
    exclude_border: bool,
    min_area: int | None,
    max_area: int | None,
) -> np.ndarray:
    """Return which objects of *boxes* a run keeps, one boolean per label: the one object rule.

    An object is left out when it touches the image border (its label is in *border*,
    preprocessing's ``border_labels``) and ``exclude_border`` is set, or when its area is below
    ``min_area`` or above ``max_area`` (None: no bound). The cell strategy, the dataset scan and the
    run's crop-extent fit all keep objects by this rule.
    """
    kept = np.ones(boxes.labels.shape, dtype=bool)
    if exclude_border and border:
        kept &= ~np.isin(boxes.labels, np.fromiter(border, dtype=np.int64))
    if min_area is not None:
        kept &= boxes.area >= min_area
    if max_area is not None:
        kept &= boxes.area <= max_area
    return kept


def object_centroids(labels: np.ndarray, boxes: ObjectBoxes) -> tuple[np.ndarray, np.ndarray]:
    """Return the centroid (mean row, mean column) of every object of *boxes*, in its label order.

    *labels* is the mask *boxes* was computed from. The sums are exact integers, so each centroid
    equals ``np.mean`` of the object's pixel coordinates.
    """
    mask = np.asarray(labels)
    values, rows, cols = _pixels_by_label(mask)
    starts = np.searchsorted(values, boxes.labels)
    area = boxes.area.astype(np.float64)
    if starts.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    row_sums = np.add.reduceat(rows.astype(np.int64), starts)
    col_sums = np.add.reduceat(cols.astype(np.int64), starts)
    return row_sums / area, col_sums / area


def object_sides(labels, name: str = "the mask") -> dict[int, int]:
    """Label -> bounding-box side (the larger of height and width) of every interior object.

    Objects with a pixel on the image border (preprocessing's ``border_labels``) are left out (their
    box is cut by the image edge), as the crop-extent fit (:func:`cellpatcher.max_object_extent`) and
    MorphoEmbed's crops need.

    Raises
    ------
    ValueError
        As :func:`object_boxes`.
    """
    from morphobricks_preprocessing import border_labels

    boxes = object_boxes(labels, name)
    border = border_labels(labels, name)
    return {int(label): int(side) for label, side in zip(boxes.labels, boxes.side) if int(label) not in border}
