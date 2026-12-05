"""The notebook's actions on a preprocessing run, without widgets (cellpatcher.notebook_session, CP-3).

The v0.2 notebook reads every file through the preprocessing run: it is given the run's output
folder and, only for a moved experiment, where the experiment and masks are now. Its preview
patches one image with the file-run code, so it gives the patches the export gives.
"""

import csv
import shutil

import numpy as np
import pytest
import tifffile

from cellpatcher import CellPatcherConfig, read_patch_table
from cellpatcher.notebook_session import (
    export_patches_of_run,
    group_parameters_of_run,
    preview_image,
    scan_object_sizes,
    summarize_run,
)
from cellpatcher.statistics import PreprocessingCheckError
from tests.helpers import passed_on, run_folder_refusal


@pytest.fixture
def clean(tmp_path):
    from tests.helpers import make_clean_run

    return make_clean_run(tmp_path / "clean", axes="CYX", shape=(2, 32, 40), mask_types=("Cells",))


def _cell_config():
    config = CellPatcherConfig(mode="cell")
    config.cell.patch_size = 12
    config.cell.exclude_border = False
    return config


def _exported(output):
    """Return the patches an export wrote, read back from its ``patches.csv``."""
    patches, _ = read_patch_table(output / "patches.csv")
    return patches


def test_the_summary_is_what_the_run_recorded(clean):
    summary = summarize_run(clean.output)
    assert summary.images == tuple(f"{c}/rep1/{n}.ome.tif" for c in ("ctrl", "drug") for n in ("a", "b"))
    assert summary.groups == ((("ctrl", "rep1", "single"), 2), (("drug", "rep1", "single"), 2))
    # The channels offered are the canonical IDs of the run's description: channels are chosen by ID only.
    assert (summary.layout, summary.mask_types, summary.channels) == ("CYX", ("Cells",), ("ch1", "ch2"))
    assert summary.experiment_root in {clean.experiment, clean.experiment.resolve()}
    assert not summary.moved_experiment and summary.masks_argument is None


def test_an_empty_folder_is_asked_for():
    with pytest.raises(ValueError, match="preprocessing run's output folder"):
        summarize_run("  ")


def _normalized_config():
    config = _cell_config()
    config.normalization.enabled = True
    config.normalization.scope = "fov"
    return config


@pytest.mark.parametrize("make_config", [_cell_config, _normalized_config], ids=["raw", "normalized"])
def test_the_preview_gives_the_patches_the_export_gives(clean, tmp_path, make_config):
    # The preview is the file-run code on one image: the same patches (ids, coordinates, pixels;
    # normalized with the run's statistics when normalization is on) as the export, and no other.
    summary = summarize_run(clean.output)
    preview = preview_image(make_config(), summary, "drug/rep1/b.ome.tif")
    assert preview.plane.shape == (2, 32, 40)
    export_patches_of_run(make_config(), summary, tmp_path / "out")
    exported = {patch.patch_id: patch for patch in _exported(tmp_path / "out")}
    assert preview.result.patches
    assert {p.patch_id for p in preview.result.patches} == {
        p.patch_id for p in exported.values() if p.source_relative_path == "drug/rep1/b.ome.tif"
    }
    for patch, array in zip(preview.result.patches, preview.result.patch_arrays, strict=True):
        assert patch.source_relative_path == "drug/rep1/b.ome.tif"
        twin = exported[patch.patch_id]
        assert (patch.y0, patch.y1, patch.x0, patch.x1) == (twin.y0, twin.y1, twin.x0, twin.x1)
        assert np.array_equal(array, tifffile.imread(tmp_path / "out" / twin.patch_file))


def test_the_export_writes_one_table_for_the_experiment(clean, tmp_path):
    summary = summarize_run(clean.output)
    export_patches_of_run(_cell_config(), summary, tmp_path / "out")
    assert {path.name for path in (tmp_path / "out").iterdir()} == {
        "ctrl", "drug", "patches.csv", "images.csv", "positions.csv", "run_config.json",
        "settings_used.toml", "morphobricks_entry.json",  # the entry's, as the command line writes them
    }
    with open(tmp_path / "out" / "images.csv", newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 4


def test_the_export_is_the_command_lines_run(clean, tmp_path):
    # Nothing of its own: the export is cellpatcher.run_folder, so its files are those the command line writes.
    import filecmp

    from cellpatcher import run_folder
    from cellpatcher.settings import settings_from_config

    summary = summarize_run(clean.output)
    mine = export_patches_of_run(_cell_config(), summary, tmp_path / "a")
    theirs = run_folder(clean.output, tmp_path / "b", settings=settings_from_config(_cell_config()))
    names = sorted(p.relative_to(mine.output) for p in mine.output.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(theirs.output) for p in theirs.output.rglob("*") if p.is_file())
    for name in names:
        if name.name not in {"run_config.json", "morphobricks_entry.json"}:  # these name their own folder
            assert filecmp.cmp(mine.output / name, theirs.output / name, shallow=False), name


def test_an_export_with_the_same_settings_is_reused_and_another_is_refused(clean, tmp_path, monkeypatch):
    import morphobricks_preprocessing
    from morphobricks_preprocessing import EntryError

    def identity(distribution, brick_id, **_):  # a released install (a source checkout is never reused)
        return {"brick_id": brick_id, "distribution": distribution, "version": "0.10.0", "uncertain": None}

    monkeypatch.setattr(morphobricks_preprocessing, "brick_identity", identity)
    summary = summarize_run(clean.output)
    first = export_patches_of_run(_cell_config(), summary, tmp_path / "out")
    again = export_patches_of_run(_cell_config(), summary, tmp_path / "out")
    assert (first.reused, again.reused, again.output) == (False, True, first.output)
    other = _cell_config()
    other.cell.patch_size = 10
    with pytest.raises(EntryError, match="ENTRY_OUTPUT_EXISTS"):  # never overwritten
        export_patches_of_run(other, summary, tmp_path / "out")


def test_the_export_goes_beside_the_run_by_default(clean):
    result = export_patches_of_run(_cell_config(), summarize_run(clean.output))
    assert result.output == clean.output.resolve().parent / f"{clean.output.name}__cellpatcher"


@pytest.mark.parametrize("inside", ["experiment", "masks", "output"])
def test_an_output_folder_inside_the_inputs_is_refused(clean, inside):
    summary = summarize_run(clean.output)
    with pytest.raises(ValueError, match="ENTRY_OUTPUT_PLACE"):
        export_patches_of_run(_cell_config(), summary, getattr(clean, inside) / "patches")


def test_a_moved_experiment_is_read_where_it_is_now(clean, tmp_path):
    shutil.copytree(clean.experiment, tmp_path / "moved" / "experiment", copy_function=shutil.copy2)
    shutil.copytree(clean.masks, tmp_path / "moved" / "masks", copy_function=shutil.copy2)
    summary = summarize_run(clean.output, tmp_path / "moved" / "experiment", tmp_path / "moved" / "masks")
    assert summary.moved_experiment and summary.masks_argument == tmp_path / "moved" / "masks"
    result = export_patches_of_run(_cell_config(), summary, tmp_path / "out")
    assert result.record["locations"]["experiment_root"] == str((tmp_path / "moved" / "experiment").resolve())
    assert _exported(tmp_path / "out")


def test_an_image_added_after_the_run_is_refused_when_the_run_is_checked(clean):
    tifffile.imwrite(clean.experiment / "ctrl" / "rep1" / "new.tif", np.ones((2, 32, 40), np.uint16),
                     metadata={"axes": "CYX"})
    with pytest.raises(PreprocessingCheckError) as refused:
        summarize_run(clean.output)
    passed_on(refused, "RUN_FOLDER_UNRECORDED", ["ctrl/rep1/new.tif"])


def test_the_object_scan_measures_every_mask_of_the_run(clean):
    summary = summarize_run(clean.output)
    scan = scan_object_sizes(_cell_config(), summary)
    assert scan.n_images == 4
    assert scan.n_included == scan.n_objects_total > 0


def test_a_preview_of_an_image_not_in_the_run_is_refused(clean):
    summary = summarize_run(clean.output)
    with pytest.raises(ValueError, match="not one of them"):
        preview_image(_cell_config(), summary, "ctrl/rep1/other.tif")


# CP-3b: the old notebook's "Show parameters per group" table and its before/after normalization
# histograms come back, computed in the package (owner decision of 2026-11-02).


def test_the_preview_shows_patches_before_and_after_normalization(clean):
    from morphobricks_normalization import compute_plane_histogram

    from cellpatcher.normalization_review import DISPLAY_BINS

    summary = summarize_run(clean.output)
    image = "drug/rep1/b.ome.tif"
    normalized = preview_image(_normalized_config(), summary, image)
    raw = preview_image(_cell_config(), summary, image)
    assert raw.before_after == ()  # without normalization there is nothing to compare
    assert normalized.before_after
    raw_arrays = dict(zip((p.patch_id for p in raw.result.patches), raw.result.patch_arrays, strict=True))
    shown = dict(zip((p.patch_id for p in normalized.result.patches), normalized.result.patch_arrays, strict=True))
    for pair in normalized.before_after:
        # "Before" is the patch the same settings give without normalization, "after" the one they give.
        assert pair.channel == 0
        assert np.array_equal(pair.raw, raw_arrays[pair.patch_id][0])
        assert np.array_equal(pair.normalized, shown[pair.patch_id][0])
        assert np.array_equal(pair.normalized_histogram.counts,
                              compute_plane_histogram(pair.normalized, DISPLAY_BINS).counts)
    first = normalized.result.patches[0]
    offset, scale = first.normalization_parameters.offset[0], first.normalization_parameters.scale[0]
    pair = next(p for p in normalized.before_after if p.patch_id == first.patch_id)
    np.testing.assert_allclose(pair.normalized, (pair.raw - offset) / scale, rtol=1e-6)


def test_the_parameters_per_group_are_those_the_patches_get(clean, tmp_path):
    summary = summarize_run(clean.output)
    table = group_parameters_of_run(_normalized_config(), summary)
    assert (table.method, table.scope) == ("percentile", "fov")
    assert [(row["group"], row["channel"]) for row in table.rows] == [
        (f"{c}/rep1/{n}.ome.tif", channel) for c in ("ctrl", "drug") for n in ("a", "b") for channel in ("ch1", "ch2")
    ]
    assert all(row["planes"] == 1 and row["exact"] for row in table.rows)
    assert any("background included" in note for note in table.notes)  # shown, not dropped
    export_patches_of_run(_normalized_config(), summary, tmp_path / "out")
    rows = {(row["group"], row["channel"]): row for row in table.rows}
    patches = _exported(tmp_path / "out")
    assert patches
    for patch in patches:
        parameters = patch.normalization_parameters
        for channel, offset, scale in zip(parameters.channels, parameters.offset, parameters.scale, strict=True):
            row = rows[(patch.normalization_group, channel)]
            assert (row["offset"], row["scale"]) == (offset, scale)


def test_the_parameters_per_group_of_the_biological_repeat_scope(tmp_path):
    from tests.helpers import make_clean_run

    clean = make_clean_run(tmp_path / "clean", axes="CYX", shape=(2, 32, 40), mask_types=("Cells",))
    config = _normalized_config()
    config.normalization.scope = "biological_repeat"
    table = group_parameters_of_run(config, summarize_run(clean.output))
    rows = [(row["group"], row["channel"], row["planes"]) for row in table.rows]
    assert rows == [("rep1", "ch1", 4), ("rep1", "ch2", 4)]


@pytest.mark.parametrize(("change", "message"), [
    ({"enabled": False}, "Normalization is off"),
    ({"scope": "patch"}, "The patch scope has no parameters per group"),
])
def test_the_parameters_per_group_need_a_table_scope(clean, change, message):
    config = _normalized_config()
    for name, value in change.items():
        setattr(config.normalization, name, value)
    with pytest.raises(ValueError, match=message):
        group_parameters_of_run(config, summarize_run(clean.output))


def test_the_parameters_per_group_refuse_a_changed_run(clean):
    summary = summarize_run(clean.output)
    tifffile.imwrite(clean.experiment / "ctrl" / "rep1" / "new.tif", np.ones((2, 32, 40), np.uint16),
                     metadata={"axes": "CYX"})
    with pytest.raises(Exception) as refused:  # the entry passes RunInputs.open's refusal on unchanged
        group_parameters_of_run(_normalized_config(), summary)
    refusal = run_folder_refusal(refused)
    assert (refusal.code, refusal.paths) == ("RUN_FOLDER_UNRECORDED", ("ctrl/rep1/new.tif",))


def test_auto_is_one_size_fitted_to_the_run_in_the_preview_and_the_export(clean, tmp_path):
    # "auto" is the command line's: the run's largest kept object (Spec ADR 0012 FP3), not each object's own box.
    from morphobricks_preprocessing.run_inputs import RunInputs

    from cellpatcher.object_extent import fit_max_object_extent

    config = _cell_config()
    config.cell.patch_size, config.cell.exclude_border = "auto", True
    fit = fit_max_object_extent(RunInputs.open(clean.output), ["Cells"])["Cells"]
    summary = summarize_run(clean.output)
    preview = preview_image(config, summary, "drug/rep1/b.ome.tif")
    result = export_patches_of_run(config, summary, tmp_path / "out")
    unclipped = [p for p in _exported(tmp_path / "out") if not p.patch_touches_image_border]
    assert unclipped and {p.y1 - p.y0 for p in unclipped} == {fit.extent}
    assert {p.patch_id for p in preview.result.patches} <= {p.patch_id for p in _exported(tmp_path / "out")}
    assert result.record["settings"]["cell.patch_size_fitted"]["value"] == fit.extent
