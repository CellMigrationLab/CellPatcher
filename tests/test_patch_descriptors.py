"""``check_patch_descriptors``: what a measuring brick is handed for one patch set (topology plan, step 8).

Every table CellPatcher cuts passes, in every mode; each broken copy of one is refused with its row
named. The checked rules are ``PatchDescriptor``'s, so every broken table starts from a real cut.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from cellpatcher import (
    EmptyRegion,
    PatchBoundsError,
    PatchDescriptor,
    PatchPlane,
    PatchSet,
    PatchSetError,
    PlaneRefusal,
    check_patch_descriptors,
    cut_patch_set,
    cut_run_patch_sets,
)
from cellpatcher.patch_descriptors import _IDENTITY
from cellpatcher.patch_sets import MODES
from tests.helpers import preprocess, write_tiff
from tests.patch_set_cases import KEY, SETS, masks

SHAPE = (40, 48)
NOT_CUT = {
    "random_empty_region",
    "random_empty_zero",
    "random_exhausted",
    "random_too_big",
    "cell_missing",
    "cell_out_of_range",
}


def _cut(name, **changes):
    fields, fractions, side, t = SETS[name]
    plane = PatchPlane(*KEY, t=changes.get("t", t), z=changes.get("z"), shape=SHAPE, masks=masks())
    return cut_patch_set(PatchSet(name=name, **fields), plane, fraction_masks=list(fractions), side=side)


def _table(name="grid_partial", key=None):
    return [descriptor.plain() for descriptor in _cut(name)[key or name]]


@pytest.mark.filterwarnings("ignore:random mode. min_mask_fraction is explicitly 0")
@pytest.mark.parametrize("name", sorted(SETS))
@pytest.mark.parametrize("plane", [{}, {"t": 2, "z": 1}])
def test_every_set_cellpatcher_cuts_passes_as_descriptors_plain_and_json(name, plane):
    if name in NOT_CUT:
        with pytest.raises((EmptyRegion, PlaneRefusal)):
            _cut(name, **plane)
        return
    for key, descriptors in _cut(name, **plane).items():
        assert descriptors
        plain = [descriptor.plain() for descriptor in descriptors]
        for table in (descriptors, plain, json.loads(json.dumps(plain))):
            assert check_patch_descriptors(key, table, SHAPE) is None


def test_the_cases_hold_every_mode_clipped_patches_and_a_repeated_draw():
    cuts = {key: value for name in set(SETS) - NOT_CUT - {"random_mask_zero"} for key, value in _cut(name).items()}
    modes = {descriptor.mode for descriptors in cuts.values() for descriptor in descriptors}
    assert modes == {"grid", "random", "cell", "whole_fov", "whole_fov_square"}
    assert any(d.clipped for d in cuts["grid_partial"]) and any(d.clipped for d in cuts["cell_numeric"])
    patch_set = PatchSet(name="r", mode="random", side=8, n=6, seed=1)
    drawn = cut_patch_set(patch_set, PatchPlane(*KEY, t=None, z=None, shape=(9, 9)))["r"]
    assert len({d.bounds for d in drawn}) < len(drawn)  # drawn with replacement: "-n2" in the patch_id
    check_patch_descriptors("r", drawn, (9, 9))


def test_object_patches_clipped_at_every_side_of_the_plane_pass():
    labels = np.zeros(SHAPE, dtype=np.int32)
    labels[1:3, 1:3], labels[37:39, 45:47] = 1, 2
    plane = PatchPlane(*KEY, t=None, z=None, shape=SHAPE, masks={"Cells": labels})
    cut = cut_patch_set(PatchSet(name="c", mode="cell", side=10, object_set="Cells"), plane)["c"]
    assert [d.bounds for d in cut] == [(0, 7, 0, 7), (33, 40, 41, 48)]
    check_patch_descriptors("c", cut, SHAPE)


def test_every_plane_of_a_run_folder_passes(tmp_path):
    rng = np.random.default_rng(0)
    write_tiff(tmp_path / "exp" / "c" / "r" / "b.tif", rng.integers(0, 9, (3, 40, 48)).astype(np.uint16), "TYX")
    from morphobricks_preprocessing.run_inputs import RunInputs

    inputs = RunInputs.open(preprocess(tmp_path / "exp", "TYX"))
    sets = [
        PatchSet(name="tiles", mode="grid", side=16, include_partial=True),
        PatchSet(name="draws", mode="random", side=8, n=5, seed=1),
        PatchSet(name="whole", mode="whole_fov", squares=True),
    ]
    cuts = list(cut_run_patch_sets(inputs, sets))
    assert len(cuts) == 3 and all(len(cut.cut) == 4 for cut in cuts)
    for cut in cuts:
        for name, descriptors in cut.cut.items():
            check_patch_descriptors(name, descriptors, SHAPE)


def test_a_set_cut_in_an_empty_region_is_an_empty_table_and_passes():
    check_patch_descriptors("tiles", (), SHAPE)  # cut_sets gives () (Spec ADR 0005 BM8)


@pytest.mark.parametrize(
    "field", ["patch_set", "patch_id", "mode", "bounds", "requested_bounds", "patch_touches_image_border"]
)
def test_a_missing_field_is_refused_and_named(field):
    table = _table()
    del table[2][field]
    with pytest.raises(PatchSetError, match=rf"'grid_partial', patch 2 .*lacks \['{field}'\]"):
        check_patch_descriptors("grid_partial", table, SHAPE)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"patch_set": "other"}, "is of the set 'other'"),
        ({"patch_id": " "}, "patch_id must be non-empty text"),
        ({"patch_id": 7}, "patch_id must be non-empty text"),
        ({"mode": "tiles"}, "mode 'tiles' is not one of"),
        ({"mode": ["grid"]}, r"mode \['grid'\] is not one of"),
        ({"mode": "random"}, "mode 'random' is not the 'grid' of patch 0"),
        ({"bounds": [0, 16.0, 32, 48]}, "are not 4 integers"),
        ({"bounds": [-1, 16, 32, 48]}, "leave the"),
        ({"bounds": [0, 16, 32, 49]}, "leave the"),
        ({"bounds": [16, 16, 32, 48]}, "are empty"),
        ({"requested_bounds": None}, "requested_bounds must be a tuple of 4 integers"),
        ({"requested_bounds": [0, 16, 32, 48.0]}, "requested_bounds must hold integers only"),
        ({"requested_bounds": [0, 16, 30, 48]}, r"clipped to the \(40, 48\) plane are"),
    ],
)
def test_a_broken_row_is_refused_and_named(changes, message):
    table = _table()
    table[2].update(changes)
    with pytest.raises(PatchSetError, match=message) as error:
        check_patch_descriptors("grid_partial", table, SHAPE)
    assert "patch set 'grid_partial', patch 2 (" in str(error.value)
    assert "PatchDescriptor.plain()" in str(error.value)


@pytest.mark.parametrize("value", [None, "no", 1])
def test_whether_a_patch_touches_the_border_is_a_boolean(value):
    table = _table()
    table[2]["patch_touches_image_border"] = value
    with pytest.raises(PatchSetError, match="patch 2 .*patch_touches_image_border must be true or false"):
        check_patch_descriptors("grid_partial", table, SHAPE)


def test_every_missing_field_of_a_row_is_named():
    table = _table()
    del table[2]["mode"], table[2]["bounds"]
    with pytest.raises(PatchSetError, match=r"patch 2 .*lacks \['mode', 'bounds'\]"):
        check_patch_descriptors("grid_partial", table, SHAPE)


def test_every_mode_cellpatcher_cuts_has_its_identity_rule():
    assert set(_IDENTITY) == {*MODES, "whole_fov_square"}


def test_a_repeated_patch_id_names_both_rows():
    table = _table()
    table[4]["patch_id"] = table[1]["patch_id"]
    with pytest.raises(PatchSetError, match=r"patch 4 .*patch_id repeats patch 1"):
        check_patch_descriptors("grid_partial", table, SHAPE)


@pytest.mark.parametrize(
    ("name", "key", "field", "values"),
    [
        ("cell_numeric", "cell_numeric", "label_id", [None, 0, -1, 1.0, True, "1"]),
        ("cell_numeric", "cell_numeric", "object_set", [None, "", 3]),
        ("whole", "whole_squares", "parent_id", [None, " "]),
    ],
)
def test_the_identity_a_mode_carries_is_needed(name, key, field, values):
    for value in values:
        table = _table(name, key)
        table[1][field] = value
        with pytest.raises(PatchSetError, match=rf"patch 1 .*needs its {field}"):
            check_patch_descriptors(key, table, SHAPE)


def test_a_table_for_another_plane_and_a_row_that_is_no_descriptor_are_refused():
    with pytest.raises(PatchSetError, match=r"border is False, but bounds .* on the \(32, 48\) plane give True"):
        check_patch_descriptors("grid_partial", _table(), (32, 48))
    with pytest.raises(PatchSetError, match="patch 0 .*is a str, not a patch descriptor"):
        check_patch_descriptors("grid_partial", ["t0"], SHAPE)


def test_the_caller_chooses_the_error():
    class RequestError(Exception):
        pass

    first = _cut("grid_partial")["grid_partial"][0]
    refused = [
        ([{}], SHAPE, PatchSetError),
        ([replace(first, bounds=None)], SHAPE, PatchBoundsError),
        ([replace(first, requested_bounds=None)], SHAPE, TypeError),
        (None, SHAPE, PatchSetError),
        *(([], shape, PatchBoundsError) for shape in (None, (40,), (0, 48), (40.0, 48))),
        ([first], (40, 48, 3), PatchBoundsError),
    ]
    for table, shape, cause in refused:
        with pytest.raises(RequestError, match="patch set 'grid_partial'") as error:
            check_patch_descriptors("grid_partial", table, shape, error=RequestError)
        assert type(error.value.__cause__) is cause
        assert ("patch 0" in str(error.value)) == (bool(table) and shape == SHAPE)
    # An optional field that is None is one not given, in a descriptor as in its plain data.
    check_patch_descriptors("grid_partial", [replace(first, mask_fractions=None)], SHAPE, error=RequestError)


@pytest.mark.parametrize("name", ["grid_partial", "grid_fractions", "random_mask_half", "cell_numeric", "whole"])
def test_the_descriptors_of_every_mode_are_the_same_after_plain_and_json_and_back(name):
    for key, descriptors in _cut(name).items():
        rows = json.loads(json.dumps([descriptor.plain() for descriptor in descriptors]))
        back = tuple(
            PatchDescriptor(**{**row, **{field: tuple(row[field]) for field in ("bounds", "requested_bounds")}})
            for row in rows
        )
        assert descriptors and back == tuple(descriptors)
        check_patch_descriptors(key, rows, SHAPE)
        check_patch_descriptors(key, back, SHAPE)


@pytest.mark.parametrize("descriptors", [{}, "", b"", {"t0": 1}, "t0"])
def test_a_mapping_or_text_is_not_a_set_of_patches(descriptors):
    with pytest.raises(PatchSetError, match="'tiles': the descriptors are a .*, not a sequence of patches"):
        check_patch_descriptors("tiles", descriptors, SHAPE)


@pytest.mark.parametrize("empty", [[], ()])
def test_an_empty_list_or_tuple_is_a_set_cut_in_an_empty_region(empty):
    check_patch_descriptors("tiles", empty, SHAPE)


@pytest.mark.parametrize("name", ["", "  ", None, 3])
def test_a_set_has_a_name(name):
    with pytest.raises(PatchSetError, match="the set's name must be non-empty text"):
        check_patch_descriptors(name, [], SHAPE)


@pytest.mark.parametrize(("name", "key"), [
    ("grid_partial", "grid_partial"), ("random_position", "random_position"), ("cell_numeric", "cell_numeric"),
    ("whole", "whole"), ("whole", "whole_squares"),
])
def test_whether_a_patch_touches_the_border_is_what_its_bounds_give(name, key):
    for index, row in enumerate(_table(name, key)):
        table = _table(name, key)
        table[index]["patch_touches_image_border"] = not row["patch_touches_image_border"]
        with pytest.raises(PatchSetError, match=f"patch {index} .*patch_touches_image_border is .*, but bounds"):
            check_patch_descriptors(key, table, SHAPE)


@pytest.mark.parametrize("value", ["false", 0, 1.0])
def test_whether_an_object_touches_the_border_is_a_boolean_when_given(value):
    table = _table("cell_numeric")
    table[1]["object_touches_image_border"] = value
    with pytest.raises(PatchSetError, match="patch 1 .*object_touches_image_border must be true, false or None"):
        check_patch_descriptors("cell_numeric", table, SHAPE)


@pytest.mark.parametrize("value", [
    "0.5", [0.5], 0.5, {"tissue": "0.5"}, {"tissue": None}, {"tissue": True}, {"tissue": 1.5}, {"tissue": -0.1},
    {"tissue": float("nan")}, {"": 0.5}, {1: 0.5},
])
def test_mask_fractions_are_names_to_numbers_from_0_to_1(value):
    table = _table("grid_fractions")
    table[1]["mask_fractions"] = value
    with pytest.raises(PatchSetError, match="patch 1 .*mask_fractions must map mask names to numbers from 0 to 1"):
        check_patch_descriptors("grid_fractions", table, SHAPE)


def test_numpy_booleans_and_numbers_and_the_ends_of_the_range_are_accepted():
    table = _table("grid_fractions")
    table[0]["patch_touches_image_border"] = np.True_
    table[0]["object_touches_image_border"] = np.False_
    table[0]["mask_fractions"] = {"tissue": np.float32(0.5), "none": 0, "all": 1.0}
    check_patch_descriptors("grid_fractions", table, SHAPE)


def test_an_object_is_in_a_set_once():
    table = _table("cell_numeric")
    table[1].update(object_set=table[0]["object_set"], label_id=table[0]["label_id"])
    with pytest.raises(PatchSetError, match="patch 1 .*is already patch 0; a set has each object once"):
        check_patch_descriptors("cell_numeric", table, SHAPE)


@pytest.mark.parametrize(("name", "key"), [
    ("grid_partial", "grid_partial"), ("random_position", "random_position"), ("whole", "whole"),
    ("whole", "whole_squares"),
])
@pytest.mark.parametrize("label", [1, 0, "1"])
def test_a_label_in_a_mode_without_objects_is_refused(name, key, label):
    table = _table(name, key)
    table[0]["label_id"] = label
    with pytest.raises(PatchSetError, match="patch 0 .*has no objects, but the patch has the label_id"):
        check_patch_descriptors(key, table, SHAPE)


def test_patch_names_that_differ_only_in_case_are_refused():
    table = _table()
    table[4]["patch_id"] = table[1]["patch_id"].swapcase()
    assert table[4]["patch_id"] != table[1]["patch_id"]
    with pytest.raises(PatchSetError, match=r"patch 4 .*patch_id repeats patch 1 \(case ignored\)"):
        check_patch_descriptors("grid_partial", table, SHAPE)


def test_fields_it_does_not_know_are_accepted():
    check_patch_descriptors("grid_partial", [{**row, "added_later": 1} for row in _table()], SHAPE)
