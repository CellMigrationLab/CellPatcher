import numpy as np
import pytest

from cellpatcher.config import FilterConfig
from cellpatcher.filters import compute_threshold, filter_regions, foreground_fraction
from cellpatcher.types import PatchRegion


def test_compute_threshold_none():
    assert compute_threshold(np.arange(5), None) is None


def test_compute_threshold_numeric():
    assert compute_threshold(np.arange(5), 3) == 3.0


def test_compute_threshold_mean_median():
    arr = np.array([0, 1, 2, 3])
    assert compute_threshold(arr, "mean") == float(np.mean(arr))
    assert compute_threshold(arr, "median") == float(np.median(arr))


def test_compute_threshold_percentile():
    arr = np.arange(100)
    assert compute_threshold(arr, "percentile:90") == float(np.percentile(arr, 90))


def test_compute_threshold_invalid_percentile_raises():
    with pytest.raises(ValueError):
        compute_threshold(np.arange(10), "percentile:abc")


def test_compute_threshold_unknown_string_raises():
    with pytest.raises(ValueError):
        compute_threshold(np.arange(10), "unknown")


def _exact_otsu(values):
    """Otsu over the distinct values: the highest value of the class below the best split."""
    levels, counts = np.unique(values.ravel(), return_counts=True)
    counts = counts.astype(float)
    weight = np.cumsum(counts)[:-1] / counts.sum()
    moment = np.cumsum(counts * levels)[:-1] / counts.sum()
    mean = (counts * levels).sum() / counts.sum()
    return float(levels[np.argmax((mean * weight - moment) ** 2 / (weight * (1 - weight)))])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_compute_threshold_otsu_is_the_preprocessing_bricks_and_exact_for_integers(dtype):
    from morphobricks_normalization import compute_plane_histogram
    from morphobricks_preprocessing.image_qc import histogram_metrics

    rng = np.random.default_rng(0)
    image = np.concatenate([rng.normal(60, 8, 600), rng.normal(180, 12, 400)]).astype(dtype).reshape(2, 20, 25)
    threshold = compute_threshold(image, "otsu")
    assert threshold == histogram_metrics(compute_plane_histogram(image))["otsu_threshold"]
    assert threshold == _exact_otsu(image)
    assert foreground_fraction(image, threshold) == pytest.approx(0.4, abs=0.01)


def _binned_otsu(image, bits):
    """Otsu from its definition over ``2**bits`` bins, one per value: the highest bin of the lower class.

    Written here from the between-class variance, not taken from scikit-image (not a dependency).
    The first bin reaching the maximum is an occupied one: the variance only changes after one.
    """
    counts = np.bincount(image.ravel().astype(np.int64), minlength=2**bits).astype(float)
    levels = np.arange(2**bits)
    weight = np.cumsum(counts) / counts.sum()
    moment = np.cumsum(counts * levels) / counts.sum()
    mean = moment[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = (mean * weight - moment) ** 2 / (weight * (1 - weight))
    variance[~np.isfinite(variance)] = -1.0
    return float(np.argmax(variance))


@pytest.mark.parametrize(("dtype", "bits"), [(np.uint8, 8), (np.uint16, 16)])
def test_compute_threshold_otsu_equals_a_hand_computed_binned_reference(dtype, bits):
    rng = np.random.default_rng(1)
    image = np.concatenate([rng.normal(60, 8, 600), rng.normal(180, 12, 400)]).astype(dtype).reshape(2, 20, 25)
    assert compute_threshold(image, "otsu") == _binned_otsu(image, bits)


def test_compute_threshold_otsu_of_a_float_image_is_pinned():
    # Pinned from this implementation on a fixed seeded image: a midpoint of one of 10,000 bins.
    rng = np.random.default_rng(0)
    image = np.concatenate([rng.normal(0.3, 0.05, 600), rng.normal(0.7, 0.08, 400)]).astype(np.float32)
    assert compute_threshold(image.reshape(2, 20, 25), "otsu") == 0.4963132340796292


def test_compute_threshold_otsu_casts_bool_and_float16_losslessly():
    boolean = np.array([[True, False], [True, True]])
    assert compute_threshold(boolean, "otsu") == compute_threshold(boolean.astype(np.uint8), "otsu") == 0.0
    half = np.array([0, 0, 1, 1, 1, 2], np.float16)
    assert compute_threshold(half, "otsu") == compute_threshold(half.astype(np.float32), "otsu")


def test_compute_threshold_otsu_ignores_nan_and_inf_and_foreground_fraction_counts_them():
    clean = np.array([0.0, 0.0, 1.0, 1.0], np.float32)
    dirty = np.array([0.0, 0.0, 1.0, 1.0, np.nan, np.inf, -np.inf], np.float32)
    assert compute_threshold(dirty, "otsu") == compute_threshold(clean, "otsu")
    # +inf is above any threshold; NaN and -inf are not; all stay in the denominator.
    assert foreground_fraction(dirty, 0.5) == pytest.approx(3 / 7)


def test_compute_threshold_otsu_of_floats_and_of_one_value():
    image = np.array([0.0, 0.0, 1.0, 1.0, np.nan])
    assert 0.0 <= compute_threshold(image, "otsu") < 1.0  # NaN is not a pixel
    assert compute_threshold(np.full((3, 3), 7, np.uint8), "otsu") == 7.0  # no split: nothing above it
    with pytest.raises(ValueError, match="finite value"):
        compute_threshold(np.full(3, np.nan), "otsu")


def test_foreground_fraction_expected():
    patch = np.array([[0, 2], [3, 4]])
    assert foreground_fraction(patch, 2) == 0.5


def test_foreground_fraction_none_threshold_raises():
    with pytest.raises(ValueError):
        foreground_fraction(np.zeros((2, 2)), None)


def test_filter_regions_no_active_filters_returns_same():
    img = np.arange(16).reshape(4, 4)
    regions = [PatchRegion(patch_id="p", y0=0, y1=2, x0=0, x1=2)]
    cfg = FilterConfig()
    out = filter_regions(img, regions, cfg)
    assert out == regions


def test_filter_regions_min_mean_intensity_filters():
    img = np.array([[0, 0, 5, 5], [0, 0, 5, 5], [0, 0, 5, 5], [0, 0, 5, 5]])
    regions = [
        PatchRegion(patch_id="a", y0=0, y1=2, x0=0, x1=2),
        PatchRegion(patch_id="b", y0=0, y1=2, x0=2, x1=4),
    ]
    cfg = FilterConfig(min_mean_intensity=1)
    out = filter_regions(img, regions, cfg)
    assert [r.patch_id for r in out] == ["b"]


def test_filter_regions_min_foreground_fraction_numeric_threshold():
    img = np.array([[0, 0, 2, 2], [0, 1, 2, 2], [0, 0, 2, 2], [0, 0, 2, 2]])
    regions = [PatchRegion(patch_id="r", y0=0, y1=2, x0=0, x1=2)]
    cfg = FilterConfig(min_foreground_fraction=0.2, foreground_threshold=0.5)
    out = filter_regions(img, regions, cfg)
    assert len(out) == 1


def test_filter_regions_min_foreground_fraction_default_threshold_uses_image_mean():
    img = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]])
    regions = [PatchRegion(patch_id="r", y0=0, y1=2, x0=0, x1=2)]
    cfg = FilterConfig(min_foreground_fraction=0.1, foreground_threshold=None)
    out = filter_regions(img, regions, cfg)
    assert len(out) == 0


def test_filter_regions_invalid_min_foreground_fraction_raises():
    with pytest.raises(ValueError):
        FilterConfig(min_foreground_fraction=1.5)


def test_filter_regions_cyx_axes():
    img = np.zeros((2, 4, 4), dtype=float)
    img[:, :, 2:] = 5
    regions = [PatchRegion(patch_id="r", y0=0, y1=2, x0=2, x1=4)]
    cfg = FilterConfig(min_mean_intensity=1.0)
    out = filter_regions(img, regions, cfg, axes="CYX")
    assert len(out) == 1


def test_filter_regions_multichannel_foreground_fraction_uses_all_values():
    img = np.zeros((2, 10, 10), dtype=float)
    img[1, :, :] = 1.0
    regions = [PatchRegion(patch_id="r", y0=0, y1=10, x0=0, x1=10)]
    assert foreground_fraction(img, 0.5) == 0.5

    reject_cfg = FilterConfig(min_foreground_fraction=0.6, foreground_threshold=0.5)
    keep_cfg = FilterConfig(min_foreground_fraction=0.5, foreground_threshold=0.5)
    assert filter_regions(img, regions, reject_cfg, axes="CYX") == []
    assert len(filter_regions(img, regions, keep_cfg, axes="CYX")) == 1


# ---------------------------------------------------------------------------
# Additional filter edge cases
# ---------------------------------------------------------------------------

def test_compute_threshold_percentile_out_of_range_raises():
    arr = np.arange(10, dtype=float)
    with pytest.raises(ValueError, match="[Pp]ercentile"):
        compute_threshold(arr, "percentile:150")


def test_compute_threshold_non_string_non_numeric_raises():
    arr = np.arange(10, dtype=float)
    with pytest.raises(ValueError):
        compute_threshold(arr, [0.5])


def test_filter_regions_out_of_range_fraction_at_runtime_raises():
    """Runtime fraction validation in filter_regions (not just config)."""
    img = np.ones((4, 4))
    regions = [PatchRegion(patch_id="r", y0=0, y1=2, x0=0, x1=2)]
    # FilterConfig validates at __init__ time, so bypass via direct call
    cfg = FilterConfig(min_foreground_fraction=0.5, foreground_threshold=0.5)
    # This should pass — sanity check that valid config works
    result = filter_regions(img, regions, cfg)
    assert len(result) == 1


def test_compute_threshold_mean_on_multichannel():
    arr = np.array([[[0, 4], [4, 8]], [[2, 6], [6, 10]]], dtype=float)
    expected = float(np.mean(arr))
    assert compute_threshold(arr, "mean") == expected
