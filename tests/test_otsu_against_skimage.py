"""CellPatcher's Otsu threshold against scikit-image's ``threshold_otsu``, and every known difference.

PR #158 replaced scikit-image's Otsu with the preprocessing brick's (``image_qc.histogram_metrics`` on
the normalization brick's histogram; Spec ADR 0014 S8). scikit-image is a test-only dependency here
(the ``test`` extra), used to compare; the package never imports it. Measured with scikit-image 0.26.0:

Agree exactly (threshold and foreground fraction), asserted with ``==``:

- ``uint8``, ``int8``, ``uint16``, ``int16``: both bin one per value; the same split.
- a constant image (any dtype): that value, nothing above it.
- sparse images and images of two levels: the same split (the lowest of equal splits).
- integers wider than 16 bits whose range fits the 65,536 bins: still one bin per value.

Differ, each pinned below to the exact values:

1. Exact ties between two splits (``test_exact_ties_are_broken_differently``). When two splits have
   the same between-class variance as exact fractions, the two implementations round differently in
   float64 and pick different splits (CellPatcher the lower one in those cases, scikit-image the
   higher). Found by sweeping 3,000 random small ``int16`` images: 3 differ, all exact ties. The
   threshold is then another valid maximum of the same criterion, and the foreground differs.
2. Floats (``float16/32/64``): scikit-image uses 256 bins over [min, max] and returns the centre of a
   bin; CellPatcher uses 10,000 bins and returns the midpoint of a bin. The thresholds differ by
   less than one scikit-image bin, and a foreground fraction by a patch or two at the boundary.
3. Integers wider than 16 bits whose range exceeds 65,536 values: CellPatcher bins into 65,536
   bins (a threshold at a bin midpoint, ``x.5`` here); scikit-image counts every value (an integer).
   scikit-image also allocates the whole value range (a 32 GiB array for a ``uint32`` image
   spanning 0 to 2**32); CellPatcher does not (not tested: it needs that allocation).
4. Non-finite values: scikit-image raises ``ValueError``; CellPatcher ignores NaN and +/-inf for the
   threshold (the threshold equals that of the finite values alone).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from cellpatcher.filters import compute_threshold, foreground_fraction

skimage_filters = pytest.importorskip("skimage.filters", reason="scikit-image (test extra) not installed")


def _cellpatcher(image):
    return compute_threshold(image, "otsu")


def _skimage(image):
    return float(skimage_filters.threshold_otsu(image))


def _two_clusters(low, high, n=500, width=0.1):
    """Two evenly spread clusters around *low* and *high* (deterministic, no random draws)."""
    spread = np.linspace(-1, 1, n) * width * (high - low)
    return np.concatenate([low + spread, high + spread])


def _agree(image):
    cellpatcher, reference = _cellpatcher(image), _skimage(image)
    assert cellpatcher == reference, (image.dtype, cellpatcher, reference)
    assert foreground_fraction(image, cellpatcher) == foreground_fraction(image, reference)
    return cellpatcher


def _normal_image(low, high, dtype, seed):
    rng = np.random.default_rng(seed)
    values = np.concatenate([rng.normal(low, 8, 600), rng.normal(high, 12, 400)])
    info = np.iinfo(dtype)
    return np.clip(np.round(values), info.min, info.max).astype(dtype).reshape(20, 50)


@pytest.mark.parametrize(
    ("dtype", "low", "high"),
    [(np.uint8, 60, 180), (np.int8, -60, 60), (np.uint16, 3000, 40000), (np.int16, -9000, 9000)],
)
def test_integers_up_to_16_bits_agree_exactly(dtype, low, high):
    _agree(_normal_image(low, high, dtype, seed=0))


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int64, np.float16,
                                   np.float32, np.float64])
def test_a_constant_image_agrees_and_has_nothing_above_it(dtype):
    image = np.full((4, 4), 3, dtype)
    assert _agree(image) == 3.0
    assert foreground_fraction(image, 3.0) == 0.0


def test_sparse_and_two_level_images_agree():
    sparse = np.zeros((50, 50), np.uint16)
    sparse[0, 0], sparse[1, 1] = 1000, 500
    assert _agree(sparse) == 0.0
    assert foreground_fraction(sparse, 0.0) == 2 / 2500
    two_levels = np.array([[0] * 50 + [255] * 50] * 2, np.uint8)
    assert _agree(two_levels) == 0.0  # every split from 0 to 254 is equal: the lowest, in both


@pytest.mark.parametrize("counts", [(10, 10, 10, 10), (5, 5, 5, 5), (1, 1, 1, 1), (2, 1, 2), (3, 1, 1, 3)])
def test_equal_counts_at_even_steps_agree(counts):
    image = np.repeat(np.arange(len(counts)) * 5, counts).astype(np.uint8)
    _agree(image)


def test_a_wide_integer_whose_range_fits_the_bins_agrees():
    image = _two_clusters(20000, 50000, width=0.05).astype(np.uint32)  # a range of 33,000 values
    assert _agree(image) == 21500.0


def _split_variances(levels, counts):
    """The between-class variance of every split after a level, as exact fractions."""
    total = sum(counts)
    found = []
    for index in range(len(levels) - 1):
        below, above = sum(counts[: index + 1]), total - sum(counts[: index + 1])
        mean_below = Fraction(sum(v * c for v, c in zip(levels[: index + 1], counts[: index + 1], strict=True)), below)
        mean_above = Fraction(sum(v * c for v, c in zip(levels[index + 1 :], counts[index + 1 :], strict=True)), above)
        found.append(Fraction(below * above, total * total) * (mean_below - mean_above) ** 2)
    return found


@pytest.mark.parametrize(
    ("levels", "counts", "cellpatcher", "reference"),
    [
        ((3, 7, 11), (3, 4, 3), 3.0, 7.0),  # the splits after 3 and after 7 are both 48/7
        ((4, 7, 9, 11), (4, 3, 2, 2), 4.0, 7.0),  # both 36/7
        ((7, 9, 10, 11), (1, 1, 4, 4), 9.0, 7.0),  # both 1
    ],
)
def test_exact_ties_are_broken_differently(levels, counts, cellpatcher, reference):
    image = np.repeat(levels, counts).astype(np.int16)
    variances = _split_variances(levels, counts)
    best = max(variances)
    assert variances.count(best) == 2  # a tie, as exact fractions
    assert (_cellpatcher(image), _skimage(image)) == (cellpatcher, reference)
    for threshold in (cellpatcher, reference):  # both are a maximum of the criterion
        assert variances[levels.index(int(threshold))] == best
    assert foreground_fraction(image, cellpatcher) != foreground_fraction(image, reference)


def test_every_disagreement_on_random_small_integer_images_is_an_exact_tie():
    """3 of these 3,000 images (seed 1) differ; each is a tie between two splits, as the test above."""
    rng = np.random.default_rng(1)
    different = 0
    for _ in range(3000):
        levels = np.sort(rng.choice(np.arange(-5, 12), rng.integers(2, 6), replace=False))
        counts = rng.integers(1, 5, len(levels))
        image = np.repeat(levels, counts).astype(np.int16)
        cellpatcher, reference = _cellpatcher(image), _skimage(image)
        if cellpatcher != reference:
            different += 1
            variances = _split_variances([int(v) for v in levels], [int(c) for c in counts])
            for threshold in (cellpatcher, reference):
                assert variances[list(levels).index(int(threshold))] == max(variances)
    assert different == 3


@pytest.mark.parametrize(
    ("dtype", "cellpatcher", "reference", "fractions"),
    [
        (np.float64, 0.259988, 0.25953125000000005, (0.501, 0.502)),
        (np.float32, 0.2599880028806627, 0.25953125953674316, (0.501, 0.502)),
        (np.float16, 0.25997742309570315, 0.259521484375, (0.5, 0.502)),
    ],
)
def test_floats_differ_by_the_bin_count(dtype, cellpatcher, reference, fractions):
    """256 bins (scikit-image) against 10,000 (CellPatcher); the difference is under one 256th of the range."""
    image = _two_clusters(0.2, 0.8).astype(dtype)
    assert (_cellpatcher(image), _skimage(image)) == (cellpatcher, reference)
    assert (foreground_fraction(image, cellpatcher), foreground_fraction(image, reference)) == fractions
    assert abs(cellpatcher - reference) < float(image.max() - image.min()) / 256


def test_a_float_ramp_and_a_wide_float_range_differ_by_the_bin_count():
    ramp = np.linspace(0, 1, 1000)
    assert (_cellpatcher(ramp), _skimage(ramp)) == (0.49945, 0.498046875)
    wide = _two_clusters(-1e3, 5e3)
    assert (_cellpatcher(wide), _skimage(wide)) == (-400.1200000000001, -404.6875)


@pytest.mark.parametrize(
    ("dtype", "low", "high", "cellpatcher", "reference", "fractions"),
    [
        (np.uint32, 1e5, 3e5, 119999.5, 120000.0, (0.501, 0.5)),
        (np.int32, -1e5, 1e5, -80000.5, -80000.0, (0.501, 0.5)),
        (np.int64, -1e5, 1e5, -80000.5, -80000.0, (0.501, 0.5)),
    ],
)
def test_integers_wider_than_16_bits_with_a_wide_range_differ_by_the_bin_midpoint(
    dtype, low, high, cellpatcher, reference, fractions
):
    """A range of 240,000 values in 65,536 bins: the midpoint of a bin of 3.66 values, not a value."""
    image = _two_clusters(low, high).astype(dtype)
    assert (_cellpatcher(image), _skimage(image)) == (cellpatcher, reference)
    assert (foreground_fraction(image, cellpatcher), foreground_fraction(image, reference)) == fractions


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
def test_non_finite_values_are_ignored_here_and_refused_by_scikit_image(dtype):
    clean = _two_clusters(0.2, 0.8).astype(dtype)
    dirty = clean.copy()
    dirty[:5] = [np.nan, np.inf, -np.inf, np.nan, np.inf]
    with pytest.raises(ValueError, match="not finite"):
        _skimage(dirty)
    assert _cellpatcher(dirty) == _cellpatcher(dirty[np.isfinite(dirty)])
