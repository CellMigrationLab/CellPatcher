"""One rule decides which objects a run keeps (border and area), everywhere it is applied.

The cell strategy, the dataset scan (``cell_scan``) and the run's crop-extent fit
(``object_extent``) all keep an object by :func:`cellpatcher.object_geometry.kept_objects`. The
strategy's patches are compared with a per-object reference computed here independently (one
``np.where`` per object, as the strategy computed them before it used ``object_boxes``).
"""

from __future__ import annotations

import numpy as np
import pytest
from morphobricks_preprocessing import border_labels

from cellpatcher.cell_scan import scan_cell_objects
from cellpatcher.config import CellConfig
from cellpatcher.object_extent import max_object_extent
from cellpatcher.object_geometry import kept_objects, object_boxes
from cellpatcher.strategies.cell import CellSegmentationStrategy


def _masks():
    """Instance masks with odd shapes, objects on every edge, gaps in the labels and a large label."""
    rng = np.random.default_rng(7)
    masks = []
    for shape in ((23, 31), (40, 17), (9, 9)):
        mask = np.zeros(shape, dtype=np.int32)
        for label in (1, 2, 5, 9, 70000):
            y, x = rng.integers(0, shape[0]), rng.integers(0, shape[1])
            h, w = rng.integers(1, 8), rng.integers(1, 8)
            mask[y : y + h, x : x + w] = label
        mask[rng.random(shape) < 0.03] = 3  # a scattered object
        masks.append(mask)
    edge = np.zeros((12, 12), dtype=np.int32)
    edge[0, 4:7], edge[5:8, 11], edge[11, 0], edge[4:6, 4:9] = 1, 2, 3, 4
    masks.append(edge)
    return masks


CONFIGS = [
    CellConfig(patch_size="auto", center_on="bbox_center"),
    CellConfig(patch_size="auto", center_on="centroid", exclude_border=False),
    CellConfig(patch_size=7, center_on="centroid", min_area=3),
    CellConfig(patch_size=6, center_on="bbox_center", exclude_border=False, min_area=2, max_area=20),
]


def _reference(mask, config):
    """The strategy's rectangles, computed one object at a time."""
    image_h, image_w = mask.shape
    border = border_labels(mask)
    found = []
    for label in sorted(int(v) for v in np.unique(mask) if v != 0):
        ys, xs = np.where(mask == label)
        area = int(ys.size)
        if area < config.min_area or (config.max_area is not None and area > config.max_area):
            continue
        if config.exclude_border and label in border:
            continue
        y_min, y_max, x_min, x_max = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        size = max(y_max - y_min + 1, x_max - x_min + 1) if config.patch_size == "auto" else config.patch_size
        if config.center_on == "centroid":
            cy, cx = float(np.mean(ys)), float(np.mean(xs))
        else:
            cy, cx = (y_min + y_max + 1) / 2.0, (x_min + x_max + 1) / 2.0
        y0, x0 = int(round(cy - size / 2.0)), int(round(cx - size / 2.0))
        y1, x1 = y0 + size, x0 + size
        y0, x0, y1, x1 = max(0, y0), max(0, x0), min(image_h, y1), min(image_w, x1)
        if y1 <= y0 or x1 <= x0:
            continue
        found.append((label, y0, y1, x0, x1, cy, cx, area, label in border))
    return found


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("number", range(len(_masks())))
def test_the_strategys_patches_are_the_per_object_reference(config, number):
    mask = _masks()[number]
    regions = CellSegmentationStrategy(config).generate_regions(image_shape=mask.shape, labels=mask)
    found = [
        (r.label_id, r.y0, r.y1, r.x0, r.x1, r.center_y, r.center_x, r.area_px, r.touches_border) for r in regions
    ]
    assert found == _reference(mask, config)


@pytest.mark.parametrize("config", CONFIGS)
def test_scan_strategy_and_fit_keep_the_same_objects(config):
    for mask in _masks():
        boxes = object_boxes(mask)
        rule = {"exclude_border": config.exclude_border, "min_area": config.min_area, "max_area": config.max_area}
        kept_flags = kept_objects(boxes, border_labels(mask), **rule)
        kept = {int(v) for v in boxes.labels[kept_flags]}
        regions = CellSegmentationStrategy(config).generate_regions(image_shape=mask.shape, labels=mask)
        scanned = scan_cell_objects(image_shape=mask.shape, labels=mask, config=config)
        assert {r.label_id for r in regions} <= kept  # a patch clipped to nothing is dropped
        assert {r.label_id for r in scanned if r.included} == kept
        if kept:
            fit = max_object_extent(
                [("plane", mask)], "mask", keep_border_objects=not config.exclude_border,
                min_area=config.min_area, max_area=config.max_area,
            )
            assert fit.extent == max(int(s) for s, k in zip(boxes.side, kept_flags, strict=True) if k)
