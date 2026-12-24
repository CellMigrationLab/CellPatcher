"""Loading the preprocessing outputs and the checks of docs/advanced/normalization_contract.md §5.

The fixtures are simulated experiments whose ``plane_histograms.parquet`` and
``run_manifest.json`` are written by the real ``morphobricks_preprocessing``
package (a core dependency), and read back through its ``RunInputs`` (CP-1).
"""

import importlib.util
import os
import shutil

import numpy as np
import pytest

from cellpatcher.config import CellPatcherConfig, GridConfig
from cellpatcher.orchestration import patch_run
from cellpatcher.run_open import load_plane_statistics
from cellpatcher.statistics import (
    INSTALL_COMMAND,
    PreprocessingCheckError,
    SourcePlane,
    check_images,
    check_planes,
)
from tests.helpers import run_described

needs_preprocessing = pytest.mark.skipif(
    importlib.util.find_spec("morphobricks_preprocessing") is None,
    reason="needs morphobricks-preprocessing (a core dependency)",
)

# Image paths of the simulated experiment: a condition without repeat folders,
# and two technical repeats holding the same file name.
STACK_IMAGES = ("control/img1.tif", "treated/bio1/wellA/field.tif", "treated/bio1/wellB/field.tif")
STACK_LABELS = {
    "control/img1.tif": ("control", "single", "single"),
    "treated/bio1/wellA/field.tif": ("treated", "bio1", "wellA"),
    "treated/bio1/wellB/field.tif": ("treated", "bio1", "wellB"),
}
T_PLANES = 3


def _write_tiff(path, array, axes):
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, array, imagej=True, metadata={"axes": axes})


def _preprocess(root, output, axes):
    """Run the preprocessing brick on ``root`` with the fingerprint identity rule; return the output folder.

    The run is described (every run is, Spec ADR 0002 AR10). Preprocessing v0.5.0 hashes content by
    default; these tests state the fingerprint rule (``verify_content=False``) explicitly, as the tests
    of the default and strict runs state theirs.
    """
    import morphobricks_preprocessing as mbp

    result = run_described(
        root, mbp.AxisMapping(axes, axes), output_folder=output, mode=mbp.RunMode(verify_content=False)
    )
    assert result.written, [str(issue) for issue in result.issues]
    return output


@pytest.fixture
def stack_experiment(tmp_path):
    """Three uint16 time series (TYX) and their preprocessing outputs."""
    root = tmp_path / "experiment"
    rng = np.random.default_rng(0)
    for relative_path in STACK_IMAGES:
        _write_tiff(root / relative_path, rng.integers(1, 4000, (T_PLANES, 20, 24), dtype=np.uint16), "TYX")
    output = _preprocess(root, tmp_path / "preprocessing", "TYX")
    return root, output


def _read_stack(root, relative_path):
    import tifffile

    return tifffile.imread(root / relative_path)


def _stack_planes(root, relative_paths=STACK_IMAGES):
    for relative_path in relative_paths:
        stack = _read_stack(root, relative_path)
        for t in range(stack.shape[0]):
            plane = SourcePlane(relative_path, *STACK_LABELS[relative_path], t=t, axis_lengths={"T": stack.shape[0]})
            yield plane, stack[t]


def _codes(error_info):
    return [issue.code for issue in error_info.value.issues]


# ---------------------------------------------------------------------------
# The extra
# ---------------------------------------------------------------------------


def test_require_preprocessing_is_gone():
    # CP-6 (D86): the preprocessing brick is a core dependency, so there is nothing to require;
    # removed in v0.1.1 (owner decision).
    import cellpatcher
    import cellpatcher.statistics

    assert not hasattr(cellpatcher.statistics, "require_preprocessing")
    assert "require_preprocessing" not in cellpatcher.__all__


def test_the_zarr_extra_is_the_install_command():
    assert INSTALL_COMMAND == 'pip install "cellpatcher[zarr]"'


def test_the_package_exports_the_statistics_functions():
    import cellpatcher

    assert cellpatcher.load_plane_statistics is load_plane_statistics
    assert cellpatcher.check_images is check_images
    assert cellpatcher.check_planes is check_planes
    assert cellpatcher.SourcePlane is SourcePlane


# ---------------------------------------------------------------------------
# load_plane_statistics
# ---------------------------------------------------------------------------


@needs_preprocessing
def test_load_reads_rows_and_finds_the_manifest_next_to_the_table(stack_experiment):
    import morphobricks_normalization as mbn
    import morphobricks_preprocessing as mbp

    _, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)

    assert len(statistics.records) == len(STACK_IMAGES) * T_PLANES
    assert statistics.source_relative_paths == frozenset(STACK_IMAGES)
    assert statistics.manifest_path == output / mbp.MANIFEST_FILENAME
    assert statistics.manifest is not None
    assert statistics.content_sha256 == mbn.content_sha256(output / mbn.OUTPUT_FILENAME)  # ADR 0008 PQ6
    assert statistics.content_sha256 == statistics.manifest.histogram_table_content_sha256
    assert [r.source_relative_path for r in statistics.records].count("control/img1.tif") == T_PLANES


@needs_preprocessing
def test_load_missing_table_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_plane_statistics(tmp_path / "missing.csv")


# ---------------------------------------------------------------------------
# check_images
# ---------------------------------------------------------------------------


@needs_preprocessing
def test_check_images_passes_for_the_preprocessed_images(stack_experiment):
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    check_images(statistics, {path: "TYX" for path in STACK_IMAGES}, experiment_root=root)


@needs_preprocessing
def test_check_images_reports_all_images_without_rows_in_one_message(stack_experiment):
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    images = {path: "TYX" for path in (*STACK_IMAGES, "control/new.tif", "treated/bio1/wellA/later.tif")}

    with pytest.raises(PreprocessingCheckError) as error_info:
        check_images(statistics, images, experiment_root=root)
    (issue,) = error_info.value.issues
    assert issue.code == "images_without_rows"
    assert issue.paths == ("control/new.tif", "treated/bio1/wellA/later.tif")
    assert "2 images found by CellPatcher have no rows" in str(error_info.value)


def _copied_root(root, tmp_path):
    """A copy of the experiment, files keeping their modification times (CellPatcher's own root)."""
    copy = tmp_path / "copy"
    shutil.copytree(root, copy, copy_function=shutil.copy2)
    return copy


@needs_preprocessing
def test_check_images_detects_a_changed_image_in_cellpatcher_s_root(stack_experiment, tmp_path):
    # The run is unchanged where it was recorded; the images CellPatcher reads are checked
    # against its manifest with the brick's check_sources.
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    copy = _copied_root(root, tmp_path)
    image_path = copy / "control" / "img1.tif"
    stat = image_path.stat()
    os.utime(image_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    images = {path: "TYX" for path in STACK_IMAGES}

    with pytest.raises(PreprocessingCheckError) as error_info:
        check_images(load_plane_statistics(output / mbn.OUTPUT_FILENAME), images, experiment_root=copy)
    (issue,) = error_info.value.issues
    assert (issue.code, issue.paths) == ("images_changed", ("control/img1.tif",))


@needs_preprocessing
def test_check_images_detects_other_axis_roles(stack_experiment):
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    images = {path: "TYX" for path in STACK_IMAGES}
    images["control/img1.tif"] = "CYX"

    with pytest.raises(PreprocessingCheckError) as error_info:
        check_images(statistics, images, experiment_root=root)
    (issue,) = error_info.value.issues
    assert issue.code == "axis_mapping_mismatch"
    assert issue.paths == ("control/img1.tif",)
    assert "control/img1.tif: given CYX, preprocessing TYX" in issue.message


@needs_preprocessing
def test_check_images_reports_a_missing_image(stack_experiment, tmp_path):
    # preprocessing check_sources (D86): a vanished image is an issue, not a FileNotFoundError.
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    copy = _copied_root(root, tmp_path)
    (copy / "control" / "img1.tif").unlink()
    with pytest.raises(PreprocessingCheckError) as error_info:
        check_images(load_plane_statistics(output / mbn.OUTPUT_FILENAME), {p: "TYX" for p in STACK_IMAGES},
                     experiment_root=copy)
    (issue,) = error_info.value.issues
    assert (issue.code, issue.paths) == ("images_missing", ("control/img1.tif",))


@pytest.mark.skipif(importlib.util.find_spec("zarr") is None, reason="needs the 'zarr' extra")
def test_check_images_compares_the_axes_of_an_ome_zarr_image(tmp_path, monkeypatch):
    # Before D86 the axes of OME-Zarr images were not compared with the run's at all. CellPatcher
    # reads a store in its own OME-NGFF axes (by role), so those are compared with the roles the
    # preprocessing run recorded for the file.
    import morphobricks_normalization as mbn

    from tests.helpers import write_ngff

    root = tmp_path / "experiment"
    write_ngff(root / "control" / "a.ome.zarr", np.arange(192, dtype=np.uint16).reshape(3, 8, 8) + 1, "tyx")
    output = _preprocess(root, tmp_path / "preprocessing", "TYX")
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    # common.image_axes may differ from the store's order: CellPatcher matches by role.
    check_images(statistics, {"control/a.ome.zarr": "TXY"}, experiment_root=root)

    # An axis mismatch: the store reports axes ZYX, the run recorded TYX. The manifest is left alone
    # (preprocessing v0.11.0 refuses an edited manifest whose roles disagree with its own shape and
    # counts when the run is opened, before this comparison), so the header is patched instead.
    import dataclasses

    import morphobricks_preprocessing as mbp

    real_inspect_image = mbp.inspect_image

    def inspect_with_zyx(*args, **kwargs):
        return dataclasses.replace(real_inspect_image(*args, **kwargs), axes="ZYX")

    monkeypatch.setattr(mbp, "inspect_image", inspect_with_zyx)
    with pytest.raises(PreprocessingCheckError) as error_info:
        check_images(statistics, {"control/a.ome.zarr": "TYX"}, experiment_root=root)
    (issue,) = error_info.value.issues
    assert issue.code == "axis_mapping_mismatch"


@needs_preprocessing
def test_check_images_needs_the_root_with_a_manifest(stack_experiment):
    import morphobricks_normalization as mbn

    _, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    with pytest.raises(ValueError, match="experiment_root"):
        check_images(statistics, {"control/img1.tif": "TYX"})


# ---------------------------------------------------------------------------
# check_planes
# ---------------------------------------------------------------------------


@needs_preprocessing
def test_check_planes_links_every_t_plane_to_its_row(stack_experiment):
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)

    records = check_planes(statistics, _stack_planes(root))
    assert [record.plane_id for record in records] == [
        f"{path}::z=0,t={t}" for path in STACK_IMAGES for t in range(T_PLANES)
    ]
    # Each match is one channel of its row (schema version 5: a row holds every channel, by ID; C index i is
    # the row's channels[i]).
    assert {record.c for record in records} == {0}
    assert records[0].channel == records[0].record.channels[0]
    assert records[0].histogram is records[0].record.channel_histogram(records[0].channel)


@needs_preprocessing
def test_a_channel_the_row_does_not_have_is_a_missing_row(stack_experiment):
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    path = STACK_IMAGES[0]
    pixels = _read_stack(root, path)[0]
    plane = SourcePlane(path, *STACK_LABELS[path], z=0, c=1, axis_lengths=None)
    assert statistics.find_record(plane) is None
    with pytest.raises(PreprocessingCheckError) as error_info:
        check_planes(statistics, [(plane, pixels)])
    issue = error_info.value.issues[0]
    assert (issue.code, issue.paths) == ("missing_plane_rows", (f"{path}::z=0,t=0 c=1",))


@needs_preprocessing
def test_check_planes_detects_changed_pixels_without_a_manifest(stack_experiment):
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME, manifest=None)
    path = "treated/bio1/wellB/field.tif"
    stack = _read_stack(root, path)
    stack[1, 0, 0] = 65000  # a new maximum in plane t=1
    plane = SourcePlane(path, *STACK_LABELS[path], t=1, axis_lengths={"T": T_PLANES})

    with pytest.raises(PreprocessingCheckError, match="the images changed") as error_info:
        check_planes(statistics, [(plane, stack[1])])
    (issue,) = error_info.value.issues
    assert (issue.code, issue.paths) == ("pixel_values_changed", (f"{path}::z=0,t=1 c=0",))


@needs_preprocessing
def test_check_planes_compares_dtype_size_and_labels(stack_experiment):
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    path = "control/img1.tif"
    stack = _read_stack(root, path)

    def plane(t, condition="control"):
        return SourcePlane(path, condition, "single", "single", t=t, axis_lengths={"T": T_PLANES})

    with pytest.raises(PreprocessingCheckError) as error_info:
        check_planes(statistics, [
            (plane(0), stack[0].astype(np.float32)),
            (plane(1), stack[1, :10]),
            (plane(2, condition="treated"), stack[2]),
        ])
    issues = {issue.code: issue.paths for issue in error_info.value.issues}
    assert issues == {
        "label_mismatch": (f"{path}::z=0,t=2 c=0 (CellPatcher treated/single/single, table control/single/single)",),
        "dtype_mismatch": (f"{path}::z=0,t=0 c=0 (CellPatcher float32, table uint16)",),
        "pixel_count_mismatch": (f"{path}::z=0,t=1 c=0 (CellPatcher 240 pixels, table 480)",),
    }


@needs_preprocessing
def test_check_planes_reports_planes_without_rows(stack_experiment):
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    stack = _read_stack(root, "control/img1.tif")
    plane = SourcePlane("control/img2.tif", "control", "single", "single", t=0, axis_lengths={"T": T_PLANES})

    with pytest.raises(PreprocessingCheckError, match="1 plane has no row") as error_info:
        check_planes(statistics, [(plane, stack[0])])
    assert _codes(error_info) == ["missing_plane_rows"]


# ---------------------------------------------------------------------------
# Plane identity (contract §3)
# ---------------------------------------------------------------------------


@needs_preprocessing
def test_plane_id_always_has_z_and_t():
    # Absent or length-1 axes are coordinate 0, given as None or 0. The row (schema
    # version 3) is the XYC plane, so its plane_id has no channel; the name has it.
    assert SourcePlane("a.tif", "c", "b", "t").plane_id == "a.tif::z=0,t=0"
    assert SourcePlane("a.tif", "c", "b", "t", z=0, axis_lengths={"Z": 1}).plane_id == "a.tif::z=0,t=0"

    stack_plane = SourcePlane("a.tif", "c", "b", "t", z=2, c=1, axis_lengths={"Z": 3, "C": 2})
    assert stack_plane.plane_id == "a.tif::z=2,t=0"
    assert stack_plane.name == "a.tif::z=2,t=0 c=1"


def test_source_plane_reads_missing_labels_as_single():
    plane = SourcePlane("a.tif", None, None, "B02")
    assert plane.labels == ("single", "single", "B02")


def test_source_plane_needs_a_coordinate_for_longer_axes():
    with pytest.raises(ValueError, match="z coordinate is needed"):
        SourcePlane("a.tif", "c", "b", "t", axis_lengths={"Z": 3})
    with pytest.raises(ValueError, match="outside the image"):
        SourcePlane("a.tif", "c", "b", "t", c=2, axis_lengths={"C": 2})
    with pytest.raises(ValueError, match="only name the axes"):
        SourcePlane("a.tif", "c", "b", "t", axis_lengths={"Y": 1})


@needs_preprocessing
def test_two_dimensional_images_match_with_or_without_a_z_axis(tmp_path):
    import morphobricks_normalization as mbn

    root = tmp_path / "experiment"
    image = np.arange(20 * 24, dtype=np.uint16).reshape(20, 24)
    _write_tiff(root / "control" / "a.tif", image, "YX")
    output = _preprocess(root, tmp_path / "preprocessing", "YX")
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)

    # CellPatcher may read the image as YX or with a length-1 Z axis; the
    # table has the image without a Z axis. Both are the same plane.
    as_2d = SourcePlane("control/a.tif", "control", "single", "single")
    with_z = SourcePlane("control/a.tif", "control", "single", "single", z=0, axis_lengths={"Z": 1})
    records = check_planes(statistics, [(as_2d, image), (with_z, image)])
    assert [record.plane_id for record in records] == ["control/a.tif::z=0,t=0"] * 2


# ---------------------------------------------------------------------------
# Both bricks on one three-level tree
# ---------------------------------------------------------------------------


@needs_preprocessing
def test_cellpatcher_patches_link_to_the_preprocessing_rows(tmp_path):
    import morphobricks_normalization as mbn
    import tifffile

    root = tmp_path / "experiment"
    rng = np.random.default_rng(1)
    # Labels such as 001 must survive both CSVs as text ("NA" is refused as a
    # label since preprocessing v0.3.3, owner decision D-e).
    for relative_path in ("0012/img.tif", "treated/001/wellA/field.tif", "treated/001/wellB/field.tif"):
        _write_tiff(root / relative_path, rng.integers(0, 255, (16, 16), dtype=np.uint8), "YX")
    output = _preprocess(root, tmp_path / "preprocessing", "YX")
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)

    config = CellPatcherConfig(mode="grid", grid=GridConfig(tile_size=8))
    config.common.preprocessing_run = str(output)  # a file run reads through the run (CP-2a)
    patches = [patch for patch in patch_run(root, config=config).patches]
    paths = {patch.source_relative_path for patch in patches}
    assert paths == {"0012/img.tif", "treated/001/wellA/field.tif", "treated/001/wellB/field.tif"}

    check_images(statistics, {path: "YX" for path in paths}, experiment_root=root)
    planes = []
    for patch in patches:
        plane = SourcePlane(patch.source_relative_path, patch.condition, patch.biological_repeat, patch.technical_repeat)
        planes.append((plane, tifffile.imread(root / patch.source_relative_path)))
    records = check_planes(statistics, planes)

    by_path = {record.source_relative_path: record for record in records}
    for patch in patches:
        record = by_path[patch.source_relative_path]
        assert (record.condition, record.biological_repeat, record.technical_repeat) == (
            patch.condition, patch.biological_repeat, patch.technical_repeat,
        )
    assert {record.plane_id for record in records} == {f"{path}::z=0,t=0" for path in paths}


@needs_preprocessing
def test_check_planes_compares_position_id(stack_experiment):
    # Issue #46: a position_id other than the row's is refused; the image name is accepted.
    import morphobricks_normalization as mbn

    root, output = stack_experiment
    statistics = load_plane_statistics(output / mbn.OUTPUT_FILENAME)
    path = "control/img1.tif"
    stack = _read_stack(root, path)

    def plane(position_id):
        return SourcePlane(
            path, "control", "single", "single", t=0, axis_lengths={"T": T_PLANES}, position_id=position_id
        )

    assert len(check_planes(statistics, [(plane("img1"), stack[0])])) == 1
    assert len(check_planes(statistics, [(plane(None), stack[0])])) == 1  # not known: not compared
    with pytest.raises(PreprocessingCheckError, match="another position_id") as error_info:
        check_planes(statistics, [(plane("OTHER_FOV"), stack[0])])
    issues = {issue.code: issue.paths for issue in error_info.value.issues}
    assert issues == {"position_mismatch": (f"{path}::z=0,t=0 c=0 (CellPatcher 'OTHER_FOV', table 'img1')",)}
