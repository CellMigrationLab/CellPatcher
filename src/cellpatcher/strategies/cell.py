from operator import index

import numpy as np
from morphobricks_preprocessing import border_labels

from cellpatcher.axes import axis_index, normalize_axes, refuse_transposed_mask_axes
from cellpatcher.config import CellConfig
from cellpatcher.errors import LabelRangeError
from cellpatcher.mask_policy import refuse_in_memory_policy
from cellpatcher.object_geometry import kept_objects, object_boxes, object_centroids
from cellpatcher.setting_checks import check_cell_settings
from cellpatcher.strategies.base import BasePatchStrategy, _spatial_shape_from_axes
from cellpatcher.types import PatchRegion


def _refuse_plane_axes(mask_axes: str, labels: np.ndarray) -> None:
    """Refuse labels with a Z or T axis, naming ``z_policy``/``t_policy`` (or 2-D masks).

    A Z or T axis is not a label layer, and a file run refuses ``common.mask_axes`` (its masks are
    read in the roles the run recorded).
    """
    planes = [axis for axis in "TZ" if len(mask_axes) == labels.ndim and axis in mask_axes]
    if planes:
        policies = " and ".join(f"common.{axis.lower()}_policy" for axis in planes)
        raise ValueError(
            f"The labels (axes '{mask_axes}', shape {labels.shape}) have "
            f"{' and '.join(planes)} planes, but cell mode needs one 2-D (YX) label plane per "
            f"patch. Set {policies} (e.g. 'all' for one patch per plane, or 'first'/'select' "
            "for one plane), or give 2-D (YX) masks (in a file run: the preprocessing run's "
            "masks)."
            + (
                " A Z axis longer than 1 is refused under every z_policy: project or select it first "
                "with `convert --project` in morphobricks-preprocessing."
                if "Z" in planes
                else ""
            )
        )


def object_set_name(image_id: object = None) -> str:
    """Return how an in-memory object set is named in ``A_MASK_NOT_INSTANCES``: ``the mask of <image_id>``."""
    return "the mask" if image_id is None else f"the mask of {image_id}"


class CellSegmentationStrategy(BasePatchStrategy):
    mode = "cell"
    # Coordinates are generated in Y/X patch space and clipped to image bounds.
    # Therefore, fixed patch_size near borders can yield smaller PatchRegion extents.
    # If a fixed downstream array size is needed, use extraction padding/resizing:
    # pad_mode="constant" fills the requested_* square (cellpatcher.extract.padded_rectangle).

    def __init__(self, config: CellConfig | None = None, mask_axes: str = "YX") -> None:
        self.config = config if config is not None else CellConfig()
        refuse_transposed_mask_axes(mask_axes)  # a label plane is taken as Y, X in its stored order
        self.mask_axes = normalize_axes(mask_axes)

    def object_labels(self, selected: np.ndarray, *, image_id: object = None) -> np.ndarray:
        """Return the object labels of a 2D integer instance plane, as int32.

        Decision D47: an integer mask is instance labels, used as given (a 0/1 or 0/255
        integer mask is one object). Nothing is labelled here (Spec ADR 0005 BM2, BM4): a
        boolean, float or other mask is refused with ``A_MASK_NOT_INSTANCES``
        (:meth:`_select_label_plane` checks the object set as given), and a file run's ``binary``
        mask arrives already as the objects ``RunInputs.read_objects`` gives under the recorded
        conversion.

        Integer labels are checked with the preprocessing brick's ``check_labels``, the one
        label rule of every MorphoBricks brick (decision D-b): from 0 to the int32 maximum.

        Raises
        ------
        morphobricks_preprocessing.mask_rules.MaskNotInstancesError
            ``A_MASK_NOT_INSTANCES`` for a plane that is not an integer array.
        LabelRangeError
            (a ``ValueError``) for negative labels or labels above the int32 maximum.
        """
        from morphobricks_preprocessing.masks import check_labels, check_object_set

        where = f" (image {image_id})" if image_id is not None else ""
        name = f"The mask{where}"
        check_object_set(selected, name=object_set_name(image_id))
        try:
            check_labels(selected, name)
        except ValueError as exc:
            smallest = int(selected.min())
            raise LabelRangeError(str(exc), label=smallest if smallest < 0 else int(selected.max())) from None
        return selected.astype(np.int32, copy=False)

    def _select_label_plane(self, labels, *, image_id: object = None):
        """Return the one 2-D label plane of *labels* (a single-layer label mask), or refuse them.

        *labels* must be an object set as given in memory: a plain integer NumPy array
        (``A_MASK_NOT_INSTANCES`` otherwise, Spec ADR 0005 BM4), and ``binary_mask_policy`` is
        refused (in memory nothing is converted). A C axis of length 1 is dropped; a
        mask of several layers is refused, never one chosen by its position (owner decision of 13
        November 2026): give each layer as its own mask.
        """
        from morphobricks_preprocessing.masks import check_object_set

        refuse_in_memory_policy(self.config.binary_mask_policy, "CellSegmentationStrategy.generate_regions")
        check_object_set(labels, name=object_set_name(image_id))
        # A plain 2D label array needs no channel handling at all.
        arr = np.asarray(labels)
        if arr.ndim == 2:
            return arr
        if arr.ndim < 2:
            raise ValueError(f"labels must be at least 2D, got ndim={arr.ndim}.")
        # arr.ndim > 2: a channel (or other extra) axis must be resolved
        # down to 2D explicitly -- there's no safe default to guess here.
        _refuse_plane_axes(self.mask_axes, arr)
        if len(self.mask_axes) != arr.ndim:
            raise ValueError(
                f"mask_axes length ({len(self.mask_axes)}) must match labels.ndim ({arr.ndim})."
            )
        c_axis = axis_index(self.mask_axes, "C")
        if c_axis is None or arr.shape[c_axis] != 1:
            raise ValueError(
                f"The labels (mask_axes '{self.mask_axes}', shape {arr.shape}) are not one label layer: cell mode "
                "needs a single-layer label mask, and a layer is never chosen by its position. Give each layer as "
                "its own mask."
            )
        selected = np.take(arr, 0, axis=c_axis)  # the one layer
        if selected.ndim != 2:
            raise ValueError(f"The labels' one layer is {selected.ndim}D; expected 2D (YX).")
        return selected

    def generate_regions(self, *, image_shape, labels=None, image_id=None, axes: str = "YX") -> list[PatchRegion]:
        check_cell_settings(self.config)  # the config is mutable: re-checked where it is used
        image_h, image_w = _spatial_shape_from_axes(image_shape, axes=axes)

        if labels is None:
            raise ValueError("labels is required for cell mode.")

        selected = self._select_label_plane(labels, image_id=image_id)
        if selected.ndim != 2:
            raise ValueError("Selected labels must be 2D after channel selection.")
        if selected.shape != (image_h, image_w):
            raise ValueError(f"labels shape {selected.shape} must match image YX shape {(image_h, image_w)}.")
        if selected.size == 0:
            raise ValueError("labels must not be empty.")

        labeled = self.object_labels(selected, image_id=image_id)

        # Every object's box and area in one pass; which objects are kept is the one object rule
        # (kept_objects), with preprocessing's border rule (Spec ADR 0012 FP9).
        boxes = object_boxes(labeled)
        border_objects = border_labels(labeled)
        rule = {"exclude_border": self.config.exclude_border, "min_area": self.config.min_area,
                "max_area": self.config.max_area}
        kept = kept_objects(boxes, border_objects, **rule)
        centroids = object_centroids(labeled, boxes) if self.config.center_on == "centroid" else None
        patches: list[PatchRegion] = []

        # One patch per kept object; objects are skipped (not raised on) when they fail the
        # size/border criteria, since a dataset naturally mixes objects that should and shouldn't
        # be patched.
        for number in np.flatnonzero(kept):
            label_id, area_px = int(boxes.labels[number]), int(boxes.area[number])
            y_min, y_max = int(boxes.y_min[number]), int(boxes.y_max[number])
            x_min, x_max = int(boxes.x_min[number]), int(boxes.x_max[number])
            touches_border = label_id in border_objects

            # 'auto' sizes the patch to just cover the object's own bounding
            # box (a square large enough for its longer side); otherwise
            # every object gets the same fixed patch size.
            # (check_cell_settings has checked that a fixed size is an integer >= 1; index
            # gives a NumPy integer as an int, so the patch coordinates are Python ints.)
            side = max(y_max - y_min + 1, x_max - x_min + 1)
            patch_size = side if self.config.patch_size == "auto" else index(self.config.patch_size)

            if self.config.center_on == "centroid":
                center_y, center_x = float(centroids[0][number]), float(centroids[1][number])
            elif self.config.center_on == "bbox_center":
                center_y = (y_min + y_max + 1) / 2.0
                center_x = (x_min + x_max + 1) / 2.0
            else:
                raise ValueError(f"Unsupported center_on: {self.config.center_on}")

            # Build a patch_size x patch_size square centered on the object,
            # then clip it to the image bounds -- this is why a fixed
            # patch_size can still yield a smaller region near an edge (see
            # the class-level note above).
            y0 = int(round(center_y - patch_size / 2.0))
            x0 = int(round(center_x - patch_size / 2.0))
            y1 = y0 + patch_size
            x1 = x0 + patch_size

            requested = {"requested_y0": y0, "requested_y1": y1, "requested_x0": x0, "requested_x1": x1}
            y0 = max(0, y0)
            x0 = max(0, x0)
            y1 = min(image_h, y1)
            x1 = min(image_w, x1)

            if y1 <= y0 or x1 <= x0:
                continue
            own = float(np.count_nonzero(labeled[y0:y1, x0:x1] == label_id)) / ((y1 - y0) * (x1 - x0))

            patch_id = f"label{label_id}"
            patches.append(
                PatchRegion(
                    patch_id=patch_id,
                    image_id=image_id,
                    mode=self.mode,
                    y0=y0,
                    y1=y1,
                    x0=x0,
                    x1=x1,
                    label_id=label_id,
                    center_y=center_y,
                    center_x=center_x,
                    touches_border=touches_border,
                    area_px=area_px,
                    **requested,
                    patch_touches_image_border=y0 == 0 or x0 == 0 or y1 == image_h or x1 == image_w,
                    # touches_border above is this one: the object's own pixels.
                    object_touches_image_border=touches_border,
                    mask_fractions={"own_object": own},
                )
            )

        return sorted(patches, key=lambda p: int(p.label_id or 0))
