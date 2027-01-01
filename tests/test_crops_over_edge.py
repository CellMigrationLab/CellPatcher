"""How many crops reach over the edge of the image: counted once, said in words, recorded."""

import json
import warnings

import numpy as np
import pytest

from cellpatcher import over_edge_texts, reaches_over_edge, run_folder, run_patching
from cellpatcher.cli import main
from cellpatcher.config import CellConfig, CellPatcherConfig
from tests.helpers import named
from tests.test_cell_padding import _scene
from tests.test_entry import _cell, _run, _with


def _regions(image, labels, side):
    config = CellPatcherConfig(mode="cell", cell=CellConfig(patch_size=side))
    return run_patching(image, labels, config, image_metadata=named(image)).patches


@pytest.mark.parametrize("side", [17, 18, 30, 35, 60, 61])
@pytest.mark.parametrize("wider", [(0, 0), (0, 50), (50, 0)])  # square, wide and tall images
def test_the_count_is_the_crops_with_a_pixel_outside_the_image(side, wider):
    image, labels = (np.pad(plane, [(0, more) for more in wider]) for plane in _scene())
    inside = np.pad(np.ones(image.shape, bool), side)
    for margin in (0, side):  # the plain image, and one the caller made larger on every side
        for region in _regions(np.pad(image, margin), np.pad(labels, margin), side):
            shift = side - margin
            rows = slice(region.requested_y0 + shift, region.requested_y1 + shift)
            crop = inside[rows, region.requested_x0 + shift : region.requested_x1 + shift]
            assert reaches_over_edge(region, image.shape, margin=margin) == (not crop.all())


def test_a_crop_that_ends_at_the_edge_does_not_reach_over_it():
    labels = np.zeros((40, 40), int)
    labels[5:15, 5:15] = 1
    assert not reaches_over_edge(_regions(labels, labels, 20)[0], labels.shape)
    assert reaches_over_edge(_regions(labels, labels, 22)[0], labels.shape)


def test_one_sentence_per_size_asked_for():
    counts = [
        {"crops": 100, "over_edge": 20, "side_px": 100, "side_um": 60.0},
        {"crops": 50, "over_edge": 7, "side_px": 120, "side_um": 60.0},
        {"crops": 150, "over_edge": 1, "side_px": 30},
        {"crops": 150, "over_edge": 0, "side_px": 20},
    ]
    assert over_edge_texts("Cells", counts) == [
        "Cells: 27 of 150 objects (18%) have a crop of 60 µm (100 to 120 pixels) that reaches over the edge of the "
        "image; that part of the crop is black. They are all kept.",
        "Cells: 1 of 150 objects (under 1%) has a crop of 30 pixels that reaches over the edge of the image; that "
        "part of the crop is black. It is kept.",
    ]
    assert over_edge_texts("Cells", []) == []


@pytest.mark.parametrize(
    ("extraction", "said"),
    [
        ({}, "the crop ends at the edge, so it is smaller"),
        (
            {"output_size": [32, 24]},
            "the crop ends at the edge, and the smaller part is resized to 32 x 24 pixels like the others, so its "
            "scale differs",
        ),
        ({"pad_mode": "constant", "constant_values": 7}, "that part is filled with the value 7"),
        ({"pad_mode": "constant", "output_size": 32}, "that part is filled with the value 0"),
    ],
)
def test_a_run_says_and_records_it_and_its_patches_are_the_same(tmp_path, extraction, said):
    run = _run(tmp_path)
    settings = _with(_cell(patch_size=5, keep_border_objects=True), "common", extraction=extraction)
    with pytest.warns(UserWarning, match="over the edge") as caught:
        result = run_folder(run.output, settings=settings)
    data = json.loads((result.output / "run_config.json").read_text(encoding="utf-8"))
    (text,) = [str(w.message) for w in caught if "over the edge" in str(w.message)]
    # Four images of 8 x 8 pixels with two cells each: one of the two is near the corner.
    assert data["crops_over_edge"] == {"object_set": "Cells", "crops": 8, "over_edge": 4, "side_px": 5}
    assert text == (
        "Cells: 4 of 8 objects (50%) have a crop of 5 pixels that reaches over the edge of the image; "
        f"{said}. They are all kept."
    )


def test_split_channels_do_not_count_an_object_twice(tmp_path):
    run, counts = _run(tmp_path), []
    for split in (False, True):
        settings = _with(_cell(patch_size=15, keep_border_objects=True), "common", extraction={"split_channels": split})
        with pytest.warns(UserWarning, match="over the edge"):
            result = run_folder(run.output, tmp_path / f"out_{split}", settings=settings)
        counts.append(json.loads((result.output / "run_config.json").read_text())["crops_over_edge"])
    assert counts[0] == counts[1]


def test_crops_inside_the_image_are_recorded_and_nothing_is_said(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_folder(_run(tmp_path).output, settings=_cell(patch_size=1))
    assert not [w for w in caught if "over the edge" in str(w.message)]
    assert json.loads((result.output / "run_config.json").read_text())["crops_over_edge"]["over_edge"] == 0


def test_a_run_without_run_config_still_says_it(tmp_path):
    settings = _with(_cell(patch_size=5, keep_border_objects=True), "common", export={"save_run_config": False})
    with pytest.warns(UserWarning, match="Cells: 4 of 8 objects .* over the edge"):
        result = run_folder(_run(tmp_path).output, settings=settings)
    assert not (result.output / "run_config.json").exists()


def test_a_fitted_size_needs_no_run_config(tmp_path):
    settings = _with(_cell(patch_size="auto", keep_border_objects=True), "common", export={"save_run_config": False})
    result = run_folder(_run(tmp_path).output, settings=settings)
    assert not (result.output / "run_config.json").exists() and (result.output / "patches.csv").is_file()


def test_the_command_line_says_it_too(tmp_path, recwarn):
    run = _run(tmp_path)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(_cell(patch_size=15, keep_border_objects=True)), encoding="utf-8")
    assert main(["run", str(run.output), "--settings", str(path)]) == 0
    assert [w for w in recwarn if "over the edge" in str(w.message)]
