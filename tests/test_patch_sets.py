"""Patch sets and the run-level crop extent, moved from MorphoFeature (Spec ADR 0012 FP3, FP4).

T4 and T5: every descriptor, plane refusal, empty region and crop-extent record equals what
MorphoFeature computed before the move (``tests/fixtures/adr0012/before.json``, its readme names the
commits). The construction rules are MorphoFeature's ``tests/test_patch_set_construction.py``'s, the
fitted side its ``tests/test_fitted_side.py``'s; the run-folder routes (``fit_max_object_extent``,
``cut_run_patch_sets``) are new, on Spec fixture ``v07``.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from morphobricks_preprocessing import FitError

from cellpatcher import (
    EmptyRegion,
    PatchPlane,
    PatchSet,
    PatchSetError,
    PlaneRefusal,
    cut_patch_set,
    cut_run_patch_sets,
    cut_sets,
    fit_max_object_extent,
    fit_patch_side,
    max_object_extent,
    object_mask_refusal,
)
from tests.patch_set_cases import EXTENTS, KEY, SETS, masks

BEFORE = json.loads((Path(__file__).parent / "fixtures" / "adr0012" / "before.json").read_text("utf-8"))
VALID = Path(__file__).parent / "spec_fixtures" / "fixtures" / "valid"
RANDOM = {"name": "s", "mode": "random", "side": 8, "n": 3, "seed": 1}


def _plane(t=None, chosen=None, position=KEY[3]):
    given = masks() if chosen is None else chosen
    return PatchPlane(*KEY[:3], position, t=t, z=None, shape=(40, 48), masks=given)


@pytest.mark.filterwarnings("ignore:random mode. min_mask_fraction is explicitly 0")
@pytest.mark.parametrize("name", sorted(SETS))
def test_t5_every_cut_equals_morphofeatures_before(name):
    fields, fractions, side, t = SETS[name]
    patch_set = PatchSet(name=name, **fields)
    try:
        cut = cut_patch_set(patch_set, _plane(t), fraction_masks=list(fractions), side=side)
        found = {key: [d.plain() for d in value] for key, value in cut.items()}
    except EmptyRegion as empty:
        found = {"empty_region": str(empty)}
    except PlaneRefusal as refusal:
        found = {"refused": refusal.reason}
    assert json.loads(json.dumps(found, sort_keys=True)) == BEFORE["cuts"][name]


@pytest.mark.parametrize("name", sorted(EXTENTS))
def test_t4_every_crop_extent_equals_morphofeatures_before(name):
    object_set, plane_masks, with_refusal = EXTENTS[name]
    every = masks()
    planes = [(f"{'/'.join(KEY[:3])}/p{i}", every[mask]) for i, mask in enumerate(plane_masks)]
    refusal = object_mask_refusal if with_refusal else None
    expected = BEFORE["extents"][name]
    if "error" in expected:  # MorphoFeature's own RequestError, now preprocessing's FIT_NO_OBJECT
        with pytest.raises(FitError) as error:
            max_object_extent(planes, object_set, refusal=refusal)
        assert error.value.code == "FIT_NO_OBJECT" and error.value.subjects == (object_set,)
        return
    extent = max_object_extent(planes, object_set, refusal=refusal)
    assert extent.record() == expected
    assert list(extent.record()) == [
        "extent",
        "plane",
        "label_id",
        "n_objects",
        "n_planes",
        *(["skipped"] if with_refusal else []),
    ]


def test_a_crop_extent_needs_a_plane_and_a_mask_cellpatcher_can_cut():
    with pytest.raises(ValueError, match="no plane given"):
        max_object_extent([], "Cells")
    with pytest.raises(ValueError, match="integer"):
        max_object_extent([("p", np.full((8, 8), 2.0))], "Cells")


@pytest.mark.parametrize("fraction", [None, 0, 0.0, 0.25, 1, 1.0])
def test_valid_mask_fields_build(fraction):
    assert PatchSet(**RANDOM).sampling_mask is None
    assert PatchSet(**RANDOM, sampling_mask="tissue", min_mask_fraction=fraction).min_mask_fraction == fraction


@pytest.mark.parametrize("wrong", [1.5, -0.1, float("nan"), float("inf"), "0.5", True, False, [1]])
def test_a_fraction_outside_zero_one_or_not_a_real_number_is_refused(wrong):
    with pytest.raises(PatchSetError, match=r"in \[0, 1\]"):
        PatchSet(**RANDOM, sampling_mask="tissue", min_mask_fraction=wrong)


def test_mask_fields_need_each_other_and_a_random_set():
    with pytest.raises(PatchSetError, match="min_mask_fraction needs a sampling_mask"):
        PatchSet(**RANDOM, min_mask_fraction=0)
    with pytest.raises(PatchSetError, match="sampling_mask must be a mask name"):
        PatchSet(**RANDOM, sampling_mask=3)
    with pytest.raises(PatchSetError, match="belong to random sets"):
        PatchSet(name="g", mode="grid", side=8, sampling_mask="tissue")
    with pytest.raises(PatchSetError, match="mode 'tiles'"):
        PatchSet(name="g", mode="tiles")


def test_plain_keeps_the_settings_of_the_mode_and_squares_add_a_set():
    assert PatchSet(name="w", mode="whole_fov", squares=True).set_names == ("w", "w_squares")
    modes = {"w": "whole_fov", "w_squares": "whole_fov_square"}
    assert PatchSet(name="w", mode="whole_fov", squares=True).modes() == modes
    assert PatchSet(**RANDOM).plain() == {**RANDOM, "seed_scope": "position"}


def test_fitted_side_is_the_largest_interior_object_and_planes_left_out_are_named():
    patch_set = PatchSet(name="c", mode="cell", side="fitted", object_set="Cells")
    every = masks()
    planes = [
        _plane(chosen={"Cells": every["Cells"]}, position="p1"),
        _plane(chosen={"Cells": every["bad"]}, position="p2"),
        _plane(chosen={}, position="p3"),
        _plane(chosen={"Cells": every["Big"]}, position="p4"),
    ]
    side, skipped = fit_patch_side(planes, patch_set)
    assert side == 18
    assert skipped == {"control/rep1/wellA/p3": "mask_missing", "control/rep1/wellA/p2": "label_out_of_range"}
    with pytest.raises(PatchSetError, match="fit the side first"):
        cut_sets([patch_set], planes[0], {}, {})
    cut, refused, notes = cut_sets([patch_set], planes[0], {}, {"c": side})
    assert [d.bounds for d in cut["c"]] == [(3, 21, 3, 21), (18, 36, 24, 42), (0, 10, 33, 51)[:2] + (33, 48)]
    assert refused == {} and notes == []


def _v07_run(tmp_path):
    from morphobricks_preprocessing.testing_described import make_described_run

    (path,) = VALID.glob("v07_*.toml")
    return make_described_run(tmp_path / "run", path.read_bytes(), masks=("Nuclei", "Cells"))


def test_a_run_folders_extent_and_patch_sets_are_those_of_its_planes(tmp_path):
    # ADR 0012 FP3, FP4 and modelling choice 7: a brick alone fits and cuts from a run folder.
    from morphobricks_preprocessing.run_inputs import RunInputs

    run = _v07_run(tmp_path)
    inputs = RunInputs.open(run.output)
    selections = inputs.resolve_request(_objects_request("Cells")).selections
    planes = [
        ("/".join(s.key), inputs.read_objects(s, "Cells", t=p.t, z=z))
        for s in selections
        for p in s.planes
        for z in p.z
    ]
    extents = fit_max_object_extent(inputs, ["Cells"])
    assert extents["Cells"] == max_object_extent(planes, "Cells")
    first = selections[0].key
    assert fit_max_object_extent(inputs, ["Cells"], fovs=[first])["Cells"].n_planes == 1
    sets = [
        PatchSet(name="cells", mode="cell", side="fitted", object_set="Cells"),
        PatchSet(name="tiles", mode="grid", side=8),
    ]
    cuts = list(cut_run_patch_sets(inputs, sets))
    assert [cut.key for cut in cuts] == [s.key for s in selections]
    for cut, (text, labels) in zip(cuts, planes, strict=True):
        plane = PatchPlane(*cut.key, t=None, z=None, shape=labels.shape, masks={"Cells": labels})
        expected, refused, _ = cut_sets(sets, plane, {}, {"cells": extents["Cells"].extent})
        assert cut.plane == text and cut.cut == expected and cut.refused == refused
    with pytest.raises(ValueError, match="not a FOV of this run"):
        list(cut_run_patch_sets(inputs, sets, fovs=[("x", "y", "z", "w")]))


def _objects_request(mask_id):
    from morphobricks_preprocessing import Capabilities, MaskRequest, Request

    return Request(masks=(MaskRequest(mask_id, "objects"),), capabilities=Capabilities(rgb_support=True))


def _morphofeature_plane_key_text(fov_fields, t, z):
    """MorphoFeature's ``PlaneKey.__str__``, a literal copy (MorphoFeature ``claude/vigilant-gauss-9m0e6o``,
    ``6b05526``, ``src/morphofeature/identity.py``), with ``PLANE_FIELDS = ("t", "z")``:

        planes = [f"{axis}{getattr(self, axis)}" for axis in self.axes]
        return "/".join([*self.fov.as_dict().values(), *planes])

    where ``axes`` are the fields of ``PLANE_FIELDS`` that are not None and ``fov.as_dict()`` the
    condition, biological repeat, technical repeat and position ID. Its run planes
    (``run_config._planes``) have ``t`` when the image has a ``T`` role and ``z`` when it has a
    ``Z`` role, of any length. Copied, not imported: MorphoFeature is not a dependency.
    """
    planes = [f"{axis}{value}" for axis, value in (("t", t), ("z", z)) if value is not None]
    return "/".join([*fov_fields, *planes])


def _plane_texts(output):
    from morphobricks_preprocessing.run_inputs import RunInputs

    from tests.test_mixed_run_layouts import _morphofeature_planes

    inputs = RunInputs.open(output)
    cuts = list(cut_run_patch_sets(inputs, [PatchSet(name="tiles", mode="grid", side=16)]))
    expected = [
        _morphofeature_plane_key_text(fov.key, t, z) for fov in inputs.fovs() for t, z in _morphofeature_planes(fov)
    ]
    return [cut.plane for cut in cuts], expected, cuts


def test_a_run_plane_is_named_by_morphofeatures_plane_key_text(tmp_path):
    # Owner decision B1 Q10 (2 December 2026): cut_run_patch_sets writes MorphoFeature's PlaneKey text.
    from tests.helpers import preprocess, write_tiff

    root = tmp_path / "exp"
    rng = np.random.default_rng(0)
    write_tiff(root / "flat" / "rep1" / "a.tif", rng.integers(0, 9, (32, 32)).astype(np.uint16), "YX")
    write_tiff(root / "time" / "rep1" / "b.tif", rng.integers(0, 9, (3, 32, 32)).astype(np.uint16), "TYX")
    found, expected, cuts = _plane_texts(preprocess(root, "TYX", missing_as_singleton=True))
    assert found == expected
    assert found == ["flat/rep1/single/a", "time/rep1/single/b/t0", "time/rep1/single/b/t1", "time/rep1/single/b/t2"]
    assert [(cut.t, cut.z) for cut in cuts] == [(0, 0), (0, 0), (1, 0), (2, 0)]


@pytest.mark.skipif(__import__("importlib").util.find_spec("zarr") is None, reason="needs the 'zarr' extra")
def test_an_axis_of_one_plane_is_in_the_plane_text_as_morphofeature_names_it(tmp_path):
    # An OME-Zarr image records T and Z of length 1: MorphoFeature's plane is (t=0, z=0), "…/t0/z0".
    from tests.helpers import preprocess, write_ngff

    root = tmp_path / "exp"
    write_ngff(root / "a.ome.zarr", np.arange(32 * 32, dtype=np.uint16).reshape(1, 1, 1, 32, 32), "tczyx")
    found, expected, cuts = _plane_texts(preprocess(root, "TCZYX"))
    assert found == expected
    assert found == ["single/single/single/a/t0/z0"]
    assert cuts[0].cut["tiles"][0].patch_id.startswith("single/single/single/a/t0000/z000/")


def test_a_crop_extent_counts_the_objects_a_cell_run_keeps_when_asked():
    # Owner decision B1 Q14: keep_border_objects, min_area and max_area; the defaults are FP3's fit.
    labels = np.zeros((32, 32), dtype=np.uint16)
    labels[4:7, 20:23] = 1  # 3x3, area 9
    labels[20:26, 20:26] = 2  # 6x6, area 36
    labels[10:20, 0:5] = 3  # 10x5 on the border, area 50
    planes = [("p", labels)]
    assert max_object_extent(planes, "C").record()["extent"] == 6
    assert max_object_extent(planes, "C", min_area=1, max_area=None) == max_object_extent(planes, "C")
    kept = max_object_extent(planes, "C", keep_border_objects=True)
    assert (kept.extent, kept.label_id, kept.n_objects) == (10, 3, 3)
    assert max_object_extent(planes, "C", max_area=20).extent == 3
    with pytest.raises(FitError):
        max_object_extent(planes, "C", min_area=40)
