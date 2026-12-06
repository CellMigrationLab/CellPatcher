import numpy as np

from cellpatcher.config import FilterConfig
from cellpatcher.extract import extract_patch
from cellpatcher.fractions import check_real_number
from cellpatcher.setting_checks import check_filter_settings, check_threshold_text


def compute_threshold(image, threshold):
    """Resolve a scalar foreground threshold from an image and threshold spec.

    Note:
        The threshold is computed over *all* values in ``image`` after ``np.asarray``.
        For multidimensional arrays (e.g. ``CYX``, ``TCZYX``), this includes all channels
        and non-spatial axes. No per-channel projection/selection is performed here.
        If channel-specific filtering is needed, pass a preselected/projection image.
    """
    arr = np.asarray(image)
    if threshold is None:
        return None
    if not isinstance(threshold, str):
        check_real_number(threshold, "threshold")  # a bool, NaN or a list is not a threshold
        return float(threshold)  # a checked number, returned as the float this function documents
    # String thresholds are resolved against `image`'s own statistics rather than being fixed
    # numbers, so the same config works across images with different intensity ranges.
    percentile = check_threshold_text(threshold)
    if percentile is not None:
        return float(np.percentile(arr, percentile))
    spec = threshold.strip().lower()
    if spec == "mean":
        return float(np.mean(arr))
    if spec == "median":
        return float(np.median(arr))
    return otsu_threshold(arr)


def otsu_threshold(image: np.typing.ArrayLike) -> float:
    """Return the Otsu threshold of all of *image*'s finite values: the preprocessing brick's.

    Spec ADR 0014 S8: one Otsu in MorphoBricks. The image is binned by the normalization brick's
    ``compute_plane_histogram`` (one bin per value for 8- and 16-bit images, so exact there) and
    split by ``image_qc.histogram_metrics``, the threshold preprocessing's image check reports: the
    value of the highest bin of the lower class, so pixels *above* it are foreground. An image of
    one value has no split; its value is returned (no pixel is above it).

    A ``bool`` image is cast to ``uint8`` and a ``float16`` image to ``float32``, both lossless, as
    the histogram does not take those types. NaN and +/-inf pixels are ignored for the threshold
    (they fall in no bin). :func:`foreground_fraction` still counts every pixel of a patch in its
    denominator: NaN and -inf are never above a threshold, and +inf always is.

    Raises
    ------
    ValueError
        If *image* has no finite value.
    """
    from morphobricks_normalization import compute_plane_histogram
    from morphobricks_preprocessing.image_qc import histogram_metrics

    arr = np.asarray(image)
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8)
    elif arr.dtype == np.float16:
        arr = arr.astype(np.float32)
    finite = arr[np.isfinite(arr)] if arr.dtype.kind == "f" else arr.ravel()
    if finite.size == 0:
        raise ValueError("foreground_threshold='otsu' needs an image with at least one finite value.")
    threshold = histogram_metrics(compute_plane_histogram(arr))["otsu_threshold"]
    return float(finite[0]) if threshold is None else float(threshold)


def foreground_fraction(patch, threshold) -> float:
    """Return fraction of values in ``patch`` above ``threshold``.

    Note:
        The fraction is computed over *all* values in the extracted patch (including
        channel/z/time axes when present). No per-channel reduction policy exists yet.
    """
    if threshold is None:
        raise ValueError("threshold is required for foreground_fraction.")
    arr = np.asarray(patch)
    return float(np.mean(arr > threshold))


def filter_regions(image, regions, config: FilterConfig, *, axes: str = "YX", pad_mode: str = "clip", constant_values=0):
    """Filter regions by intensity and/or foreground fraction.

    Current semantics are intentionally simple:
    - threshold statistics are computed over the full ``image`` array;
    - foreground fraction is computed over all values of each extracted patch.
    Users needing channel-specific behavior should pass a projected/selected image.
    """
    check_filter_settings(config)  # the config is mutable: re-checked where it is used
    # No filters configured: skip extracting every patch just to keep all of
    # them.
    if (
        config.min_foreground_fraction is None
        and config.foreground_threshold is None
        and config.min_mean_intensity is None
    ):
        return list(regions)

    # Resolve the threshold once against the full image, rather than
    # per-patch, so every region is judged against the same reference.
    threshold = None
    if config.foreground_threshold is not None:
        threshold = compute_threshold(image, config.foreground_threshold)

    kept = []
    for region in regions:
        patch = extract_patch(image, region, axes=axes, pad_mode=pad_mode, constant_values=constant_values)

        if config.min_mean_intensity is not None:
            if float(np.mean(patch)) < config.min_mean_intensity:
                continue

        if config.min_foreground_fraction is not None:
            # No explicit threshold was given: fall back to the image's own
            # mean intensity as the foreground/background split point.
            effective_threshold = threshold
            if effective_threshold is None:
                effective_threshold = float(np.mean(np.asarray(image)))
            if foreground_fraction(patch, effective_threshold) < config.min_foreground_fraction:
                continue

        kept.append(region)

    return kept
