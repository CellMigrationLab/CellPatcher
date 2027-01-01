from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from cellpatcher.axes import normalize_axes, require_spatial_axes
from cellpatcher.types import PatchRegion


def padded_rectangle(region: PatchRegion) -> tuple[int, int, int, int]:
    """Return ``(y0, y1, x0, x1)`` of the rectangle ``pad_mode="constant"`` fills for *region*.

    A cell patch near an image edge records the part inside the image (``y0`` ... ``x1``) and the square
    asked for (``requested_*``): the square is filled, so every fixed-size cell patch has its full size.
    Any other region, and a cell region without ``requested_*`` (built by hand), fills its own rectangle;
    a partial grid tile stays partial.
    """
    requested = (region.requested_y0, region.requested_y1, region.requested_x0, region.requested_x1)
    if region.mode == "cell" and None not in requested:
        y0, y1, x0, x1 = requested
    else:
        y0, y1, x0, x1 = region.y0, region.y1, region.x0, region.x1
    return int(y0), int(y1), int(x0), int(x1)


def reaches_over_edge(region: PatchRegion, shape: Sequence[int], *, margin: int = 0) -> bool:
    """Return whether the square asked for around a cell reaches over the edge of its image.

    *shape* is the image's ``(height, width)``. *margin* is how many pixels the caller added on every
    side of the image before the patches were placed: the region then lies in the larger image.
    """
    y0, y1, x0, x1 = padded_rectangle(region)
    return min(y0, x0) < margin or y1 > shape[0] + margin or x1 > shape[1] + margin


def over_edge_texts(
    name: str, counts: Iterable[Mapping[str, object]], outside: str = "that part of the crop is black"
) -> list[str]:
    """Return one sentence per crop size: how many objects have a crop that reaches over the image's edge.

    Parameters
    ----------
    name
        The object set.
    counts
        One mapping per image (or per run): ``crops``, ``over_edge`` (how many of them reach over the
        edge), ``side_px`` and, when the size was asked for in micrometres, ``side_um``. They are added
        up for each size asked for; one in micrometres can have another ``side_px`` in each image.
    outside
        What the crop holds there.

    Returns
    -------
    list of str
        Nothing for a size whose crops all lie inside their images.
    """
    sizes: dict[tuple[str, object], list[Mapping[str, object]]] = {}
    for count in counts:
        unit = "side_um" if count.get("side_um") is not None else "side_px"
        sizes.setdefault((unit, count[unit]), []).append(count)
    texts = []
    for (unit, asked), found in sizes.items():
        over, crops = (sum(int(count[key]) for count in found) for key in ("over_edge", "crops"))
        if not over:
            continue
        pixels = sorted({int(count["side_px"]) for count in found})
        size = f"{pixels[0]} pixels" if len(pixels) == 1 else f"{pixels[0]} to {pixels[-1]} pixels"
        size = f"{asked:g} µm ({size})" if unit == "side_um" else size
        share = f"{over / crops:.0%}" if over / crops >= 0.01 else "under 1%"
        have, kept = ("has", "It is kept") if over == 1 else ("have", "They are all kept")
        texts.append(
            f"{name}: {over} of {crops} objects ({share}) {have} a crop of {size} that reaches over the edge "
            f"of the image; {outside}. {kept}."
        )
    return texts


def check_constant_fits(value: float, dtype: np.dtype | type) -> None:
    """Refuse a ``constant_values`` that *dtype* cannot hold exactly (it would be changed without a word).

    An integer or boolean image holds only a whole number in its range (``-1`` would become white, ``0.5``
    would become ``0``, NaN has no integer); a float image holds NaN and any value its range reaches (a value
    is rounded to its precision, as the image's own pixels are, but never turned into infinity).
    """
    dtype = np.dtype(dtype)
    number = float(value)
    if dtype.kind == "f":
        with np.errstate(over="ignore"):
            holds = np.isnan(number) or np.isfinite(dtype.type(number)) or not np.isfinite(number)
    elif dtype.kind in "iu":
        info = np.iinfo(dtype)
        holds = np.isfinite(number) and number == np.floor(number) and info.min <= number <= info.max
    elif dtype.kind == "b":
        holds = number in (0.0, 1.0)
    else:
        return
    if not holds:
        raise ValueError(
            f"extraction.constant_values = {value!r} cannot be held exactly by the image type {dtype}: "
            "pad_mode = 'constant' would write a different number. Set constant_values to a value "
            f"{dtype} can hold, or use pad_mode = 'clip'."
        )


def extract_patch(image, region: PatchRegion, *, axes: str = "YX", pad_mode: str = "clip", constant_values=0):
    array = np.asarray(image)
    normalized_axes = normalize_axes(axes, array.ndim)
    y_idx, x_idx = require_spatial_axes(normalized_axes)

    y0, y1 = int(region.y0), int(region.y1)
    x0, x1 = int(region.x0), int(region.x1)

    if pad_mode not in {"clip", "constant"}:
        raise ValueError("pad_mode must be either 'clip' or 'constant'.")
    if pad_mode == "constant":
        check_constant_fits(constant_values, array.dtype)
        y0, y1, x0, x1 = padded_rectangle(region)

    h = array.shape[y_idx]
    w = array.shape[x_idx]

    # Intersect the requested region with the actual image bounds; this is
    # the part of the patch that can be read directly from the array.
    src_y0 = max(0, y0)
    src_y1 = min(h, y1)
    src_x0 = max(0, x0)
    src_x1 = min(w, x1)

    if src_y1 <= src_y0 or src_x1 <= src_x0:
        # The requested region doesn't overlap the image at all.
        if pad_mode == "clip":
            raise ValueError("Requested patch is completely out of image bounds.")
        # constant mode: return a fully-padded array of the requested shape
        out_shape = list(array.shape)
        out_shape[y_idx] = y1 - y0
        out_shape[x_idx] = x1 - x0
        return np.full(out_shape, constant_values, dtype=array.dtype)

    slices = [slice(None)] * array.ndim
    slices[y_idx] = slice(src_y0, src_y1)
    slices[x_idx] = slice(src_x0, src_x1)
    cropped = array[tuple(slices)]

    if pad_mode == "clip":
        # "clip" never pads: a region that runs off the image edge simply
        # comes back smaller than requested.
        return cropped

    out_h = y1 - y0
    out_w = x1 - x0
    if out_h <= 0 or out_w <= 0:
        raise ValueError("Requested region must have positive height and width.")

    # "constant" mode: pad the cropped array back out to the full requested
    # size. The padding on each side is exactly how far the requested
    # region extended past the image bounds in that direction.
    pad_top = max(0, src_y0 - y0)
    pad_bottom = max(0, y1 - src_y1)
    pad_left = max(0, src_x0 - x0)
    pad_right = max(0, x1 - src_x1)

    pad_width = [(0, 0)] * array.ndim
    pad_width[y_idx] = (pad_top, pad_bottom)
    pad_width[x_idx] = (pad_left, pad_right)

    return np.pad(cropped, pad_width=pad_width, mode="constant", constant_values=constant_values)
