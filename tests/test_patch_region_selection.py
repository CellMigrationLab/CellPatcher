"""The pixels of each object's normalization region (patch scope), against a search of the whole plane."""

import numpy as np
import pytest

from cellpatcher.normalization import _region_selection
from cellpatcher.object_geometry import box_slices
from cellpatcher.types import PatchRegion


def _whole_plane_selection(patch, region, labels, shape):
    """The region's pixels by a search of the whole plane, as _region_selection found them before."""
    if region == "mask":
        inside = np.zeros(shape, dtype=bool)
        window = slice(max(patch.y0, 0), min(patch.y1, shape[0])), slice(max(patch.x0, 0), min(patch.x1, shape[1]))
        inside[window] = labels[window] == patch.label_id
        return np.nonzero(inside)
    rows, cols = np.nonzero(labels == patch.label_id)
    return slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1)


@pytest.mark.parametrize("region", ["mask", "bbox"])
def test_the_region_of_each_object_is_that_of_a_whole_plane_search(region):
    """Same pixels in the same order: overlapping, split and gapped labels, windows cut by the edges."""
    rng = np.random.default_rng(194)
    for dtype in (np.uint8, np.uint16, np.int32, np.int64):
        labels = np.zeros((60, 75), dtype=dtype)
        for label in rng.permutation(np.arange(3, 120, 9)):
            y0, x0 = rng.integers(0, 55), rng.integers(0, 70)
            labels[y0:y0 + rng.integers(1, 20), x0:x0 + rng.integers(1, 20)] = label
        labels[rng.random(labels.shape) < 0.02] = 3  # an object in many pieces
        plane = np.arange(labels.size).reshape(labels.shape)
        boxes = box_slices(labels)
        for label in np.unique(labels[labels > 0]).tolist():
            y0, x0 = int(rng.integers(-8, 50)), int(rng.integers(-8, 65))
            patch = PatchRegion(patch_id="p", y0=y0, y1=y0 + 16, x0=x0, x1=x0 + 16, label_id=label)
            expected = plane[_whole_plane_selection(patch, region, labels, labels.shape)]
            np.testing.assert_array_equal(
                plane[_region_selection(patch, region, labels, labels.shape, boxes)], expected
            )


def test_the_box_of_a_label_the_mask_lacks_is_refused():
    labels = np.zeros((10, 10), dtype=np.uint16)
    labels[2:4, 2:4] = 1
    patch = PatchRegion(patch_id="p", y0=0, y1=5, x0=0, x1=5, label_id=2)
    with pytest.raises(ValueError, match="label 2 is not in the mask"):
        _region_selection(patch, "bbox", labels, labels.shape, box_slices(labels))
