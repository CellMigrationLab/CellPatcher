"""Cell mode with ``pad_mode="constant"``: patches at the image edge are filled to ``patch_size`` (issue #190)."""

import numpy as np
import pytest

from cellpatcher import WindowedMask, iter_exported_patches, iter_patch_arrays, iter_run_patch_arrays, run_patching
from cellpatcher.config import CellConfig, CellPatcherConfig, CommonConfig, ExportConfig, ExtractionConfig, GridConfig
from tests.helpers import cell_folders, named, preprocessed_folder

SIDE = 60
FILL = 7
# Each object is near an edge or corner without touching it: (y0, y1, x0, x1).
OBJECTS = {1: (2, 20, 40, 60), 2: (80, 98, 41, 59), 3: (40, 60, 3, 21), 4: (82, 99, 82, 99), 5: (42, 58, 42, 58)}


def _scene():
    """An image without a zero, and the labels of ``OBJECTS``."""
    image = np.arange(1000, 1000 + 100 * 100, dtype=np.uint16).reshape(100, 100)
    labels = np.zeros((100, 100), np.int32)
    for label, (y0, y1, x0, x1) in OBJECTS.items():
        labels[y0:y1, x0:x1] = label
    return image, labels


def _config(pad_mode="constant", **extraction):
    return CellPatcherConfig(
        mode="cell",
        common=CommonConfig(extract_arrays=True),
        cell=CellConfig(patch_size=SIDE),
        extraction=ExtractionConfig(pad_mode=pad_mode, constant_values=FILL, **extraction),
    )


def _run(config, image=None, labels=None):
    scene = _scene()
    image = scene[0] if image is None else image
    return run_patching(image, scene[1] if labels is None else labels, config, image_metadata=named(image))


def _filled(patch, image, fill=FILL):
    """The requested square of *patch*, cut from the image padded far beyond every edge."""
    padded = np.pad(image, SIDE, constant_values=fill)
    rows = slice(patch.requested_y0 + SIDE, patch.requested_y1 + SIDE)
    return padded[rows, patch.requested_x0 + SIDE : patch.requested_x1 + SIDE]


def test_constant_fills_every_cell_patch_to_the_requested_square():
    image, _ = _scene()
    result = _run(_config())

    assert [patch.label_id for patch in result.patches] == list(OBJECTS)
    for patch, array in zip(result.patches, result.patch_arrays, strict=True):
        assert np.array_equal(array, _filled(patch, image))
        assert (patch.output_height, patch.output_width) == (SIDE, SIDE)
        assert patch.resized is False
        top, bottom, left, right = patch.pad_top, patch.pad_bottom, patch.pad_left, patch.pad_right
        inside = array[top : SIDE - bottom, left : SIDE - right]
        assert np.array_equal(inside, image[patch.y0 : patch.y1, patch.x0 : patch.x1])
    pads = {patch.label_id: (patch.pad_top, patch.pad_bottom, patch.pad_left, patch.pad_right)
            for patch in result.patches}
    assert pads == {1: (19, 0, 0, 0), 2: (0, 19, 0, 0), 3: (0, 0, 18, 0), 4: (0, 20, 0, 20), 5: (0, 0, 0, 0)}


def test_padding_changes_no_recorded_rectangle_and_clip_still_clips():
    image, _ = _scene()
    padded, clipped = _run(_config()), _run(_config("clip"))

    names = ("patch_id", "y0", "y1", "x0", "x1", "requested_y0", "requested_y1", "requested_x0", "requested_x1")
    for one, other, array in zip(padded.patches, clipped.patches, clipped.patch_arrays, strict=True):
        assert [getattr(one, name) for name in names] == [getattr(other, name) for name in names]
        assert np.array_equal(array, image[other.y0 : other.y1, other.x0 : other.x1])
        assert (other.pad_top, other.pad_bottom, other.pad_left, other.pad_right) == (0, 0, 0, 0)


def test_channels_are_padded_alike():
    image, labels = _scene()
    config = _config()
    config.common.image_axes = "CYX"
    result = _run(config, np.stack([image, image + 1]), labels)

    for patch, array in zip(result.patches, result.patch_arrays, strict=True):
        assert np.array_equal(array, np.stack([_filled(patch, image), _filled(patch, image + 1)]))


def test_apply_mask_blanks_the_padding_too():
    image, labels = _scene()
    result = _run(_config(apply_mask=True, mask_fill_value=3))

    for patch, array in zip(result.patches, result.patch_arrays, strict=True):
        own = _filled(patch, labels, fill=0) == patch.label_id
        assert np.array_equal(array, np.where(own, _filled(patch, image), 3))


def test_padding_comes_before_resizing_so_the_patch_is_not_stretched():
    result = _run(_config(output_size=30))

    assert {array.shape for array in result.patch_arrays} == {(30, 30)}
    top_edge = result.patch_arrays[0]
    assert np.all(top_edge[:9] == FILL)  # 19 of 60 rows are padding
    assert top_edge[10:].min() > FILL
    assert all(patch.resized for patch in result.patches)


def test_lazy_delivery_equals_the_eager_arrays():
    image, labels = _scene()
    config = _config()
    result = _run(config)

    lazy = [array for _, array in iter_patch_arrays(result.patches, [image], config, masks=[labels])]
    assert all(np.array_equal(one, other) for one, other in zip(lazy, result.patch_arrays, strict=True))


def test_padding_never_decides_which_patches_the_filters_keep():
    image, labels = np.full((100, 100), 10, np.uint16), _scene()[1]
    kept = {}
    for pad_mode in ("clip", "constant"):
        config = _config(pad_mode)
        config.extraction.constant_values = 0
        config.filters.min_mean_intensity = 9.5  # a padded patch's own mean is below it
        kept[pad_mode] = [patch.label_id for patch in _run(config, image, labels).patches]
    assert kept["constant"] == kept["clip"] == list(OBJECTS)


def test_memory_limit_counts_the_padding():
    from cellpatcher.pipeline import _check_eager_memory

    image, _ = _scene()
    config = _config()
    patches = _run(config).patches
    config.normalization.enabled = True
    needed = len(patches) * SIDE * SIDE * 4
    config.normalization.memory_limit = needed
    _check_eager_memory(config, [image], patches)
    config.normalization.memory_limit = needed - 1
    with pytest.raises(ValueError, match="memory_limit"):
        _check_eager_memory(config, [image], patches)


def test_a_partial_grid_tile_is_still_not_padded():
    image, _ = _scene()
    config = CellPatcherConfig(
        mode="grid",
        common=CommonConfig(extract_arrays=True),
        grid=GridConfig(tile_size=64, include_partial=True, partial_mode="clipped"),
        extraction=ExtractionConfig(pad_mode="constant"),
    )
    result = run_patching(image, config=config, image_metadata=named(image))
    assert {array.shape for array in result.patch_arrays} == {(64, 64), (64, 36), (36, 64), (36, 36)}


def test_a_file_run_exports_and_delivers_padded_patches(tmp_path):
    images, masks = cell_folders(tmp_path)
    config = CellPatcherConfig(
        mode="cell",
        common=CommonConfig(output_dir=str(tmp_path / "out")),
        cell=CellConfig(patch_size=SIDE, exclude_border=False),
        export=ExportConfig(enabled=True),
        extraction=ExtractionConfig(pad_mode="constant"),
    )
    result = preprocessed_folder(images, masks_root=masks, config=config)

    assert any(patch.pad_top or patch.pad_bottom or patch.pad_left for patch in result.patches)
    delivered = [array for _, array in iter_run_patch_arrays(result.patches, config)]
    assert {array.shape for array in delivered} == {(SIDE, SIDE)}
    table = next(tmp_path.glob("out/**/patches.csv"))
    exported = {row["patch_id"]: array for row, array in iter_exported_patches(table)}
    assert len(exported) == len(result.patches) > 0
    for patch, array in zip(result.patches, delivered, strict=True):
        assert np.array_equal(exported[patch.patch_id], array)


def test_a_windowed_run_pads_the_edge_patches_like_a_whole_mask_run():
    """The mask is read by windows (only for the fractions): arrays, rows and fractions are the same."""
    image, labels = _scene()
    foreground = (labels > 0).astype(np.uint8)
    window = WindowedMask(
        read=lambda b: foreground[b[0] : b[1], b[2] : b[3]], shape=foreground.shape, dtype=foreground.dtype,
        memory_limit=1 << 20,
    )
    whole = run_patching(image, labels, _config(), image_metadata=named(image), fraction_masks=[{"fg": foreground}])
    windowed = run_patching(image, labels, _config(), image_metadata=named(image), fraction_masks=[{"fg": window}])
    assert any(patch.pad_top or patch.pad_bottom or patch.pad_left or patch.pad_right for patch in windowed.patches)
    assert [p.to_dict() for p in windowed.patches] == [p.to_dict() for p in whole.patches]
    for found, expected in zip(windowed.patch_arrays, whole.patch_arrays, strict=True):
        assert found.shape == (SIDE, SIDE) and np.array_equal(found, expected)


@pytest.mark.parametrize("value", [-1, 70000, 0.5, float("nan")])
def test_a_fill_the_image_type_cannot_hold_is_refused_before_any_patch(value):
    image, labels = _scene()
    config = _config()
    config.extraction.constant_values = value
    with pytest.raises(ValueError, match=r"constant_values = .* cannot be held exactly by the image type uint16"):
        run_patching(image, labels, config, image_metadata=named(image))


def test_a_nan_fill_is_accepted_on_a_float_image_and_clip_ignores_the_fill():
    image, labels = _scene()
    config = _config()
    config.extraction.constant_values = float("nan")
    result = run_patching(image.astype(np.float32), labels, config, image_metadata=named(image))
    padded = [(p, a) for p, a in zip(result.patches, result.patch_arrays, strict=True) if p.pad_top]
    assert padded and all(np.isnan(a[: p.pad_top]).all() for p, a in padded)
    config = _config("clip")
    config.extraction.constant_values = -1
    assert run_patching(image, labels, config, image_metadata=named(image)).patches
