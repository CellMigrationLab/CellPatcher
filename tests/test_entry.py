"""CellPatcher's entry on a validated run folder: Spec ADR 0007's conformance rows E1-E6.

Run folders are preprocessing's ``make_described_run`` of the vendored Spec fixtures, put into each
folder state by preprocessing's ``derive_state`` and ``report_state``; "0 reads" is preprocessing's
decoder spy. The code identity of a source checkout is uncertain (an output is then never reused,
ADR 0007 RE10), so the reuse tests give the entry a certain identity.
"""

import dataclasses
import filecmp
import json
import shutil
from pathlib import Path

import pytest
from morphobricks_preprocessing import EntryError
from morphobricks_preprocessing.testing_folder_states import REPORT_STATES, STATES, derive_state, report_state
from morphobricks_preprocessing.testing_spy import decoder_spy

import cellpatcher.entry as entry_module
from cellpatcher import run_folder
from cellpatcher.cli import main
from cellpatcher.config import CellConfig, CommonConfig, GridConfig, RandomConfig, WholeFOVConfig
from cellpatcher.entry import SETTINGS_FILE, declaration
from cellpatcher.orchestration import run_patching_condition_repeat_tree
from cellpatcher.settings import SUB_TABLES, config_from_settings, default_settings

CELLS = {"mask_id": "Cells"}
VALID = Path(__file__).parent / "spec_fixtures" / "fixtures" / "valid"
GRID = {
    "settings_version": 1,
    "common": {
        "z_policy": "keep",
        "t_policy": "keep",
        "filters": {},
        "export": {"enabled": True},
        "extraction": {},
        "matching": {},
        "normalization": {"enabled": False},
    },
    "grid": {"tile_size": 8, "overlap": 0.0, "include_partial": False, "partial_mode": "flush"},
}


def _run(tmp_path, name="v07", masks=("Nuclei", "Cells")):
    from morphobricks_preprocessing.testing_described import make_described_run

    (path,) = VALID.glob(f"{name}_*.toml")
    return make_described_run(tmp_path / "run", path.read_bytes(), masks=masks)


def _with(settings, section, **changes):
    found = json.loads(json.dumps(settings))
    found[section] = {**found.get(section, {}), **changes}
    return found


@pytest.fixture
def certain(monkeypatch):
    """Give the entry a certain code identity (a source checkout's is uncertain: never reused)."""
    import morphobricks_preprocessing

    def identity(distribution, brick_id, **_):
        return {"brick_id": brick_id, "distribution": distribution, "version": "0.10.0", "uncertain": None}

    monkeypatch.setattr(morphobricks_preprocessing, "brick_identity", identity)


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file())


# E1 --------------------------------------------------------------------------------------------


def test_e1_the_run_folder_is_the_only_path_and_its_facts_are_the_runs(tmp_path):
    from morphobricks_preprocessing.entry_record import run_folder_part
    from morphobricks_preprocessing.run_inputs import RunInputs

    run = _run(tmp_path)
    result = run_folder(run.output, settings=GRID)
    assert result.output == run.output.parent / f"{run.output.name}__cellpatcher" and not result.reused
    assert result.record["run_folder"] == run_folder_part(RunInputs.open(run.output))
    assert result.record["locations"]["experiment_root"] == str(run.experiment)
    assert set(result.record["outputs"]) == set(_files(result.output)) - {"morphobricks_entry.json"}
    assert result.record["settings"]["grid.tile_size"] == {
        "value": 8,
        "source": "given",
        "equals_default": False,
        "affects_values": True,
    }


@pytest.mark.parametrize(
    ("section", "changes", "key"),
    [
        ("common", {"preprocessing_run": "elsewhere"}, "common.preprocessing_run"),
        ("common", {"image_axes": "YX"}, "common.image_axes"),
        ("common", {"condition": "a"}, "common.condition"),
        (
            "common",
            {"normalization": {"enabled": True, "plane_histograms": "x.parquet"}},
            "common.normalization.plane_histograms",
        ),
    ],
)
def test_e1_a_fact_the_run_records_given_as_a_setting_is_refused(tmp_path, section, changes, key):
    run = _run(tmp_path)
    with decoder_spy() as calls, pytest.raises(EntryError) as error:
        run_folder(run.output, settings=_with(GRID, section, **changes))
    assert error.value.code == "ENTRY_SETTING_INVALID" and key in str(error.value)
    assert "is read from the run folder" in str(error.value)
    assert calls.total == 0 and not (run.output.parent / f"{run.output.name}__cellpatcher").exists()


# E2 --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("state", sorted(STATES))
def test_e2_each_folder_state_is_refused_with_its_code_before_any_read(tmp_path, state):
    from morphobricks_preprocessing.run_inputs import RunInputs

    found = derive_state(_run(tmp_path, "v01", masks=()), state)
    with pytest.raises(Exception) as expected:
        RunInputs.open(found.output)
    with decoder_spy() as calls, pytest.raises(Exception) as error:
        run_folder(found.output, settings=GRID)
    assert error.value.code == found.code == expected.value.code  # passed on unchanged
    assert type(error.value) is type(expected.value) and str(error.value) == str(expected.value)
    assert calls.total == 0
    assert not list(found.output.parent.glob("*__cellpatcher"))


@pytest.mark.parametrize("state", sorted(REPORT_STATES))
def test_e2_a_folder_with_a_report_and_no_manifest_is_refused_with_its_code(tmp_path, state):
    folder = tmp_path / "run"
    folder.mkdir()
    found = report_state(folder, state)
    with pytest.raises(Exception) as error:
        run_folder(found.output, settings=GRID)
    assert error.value.code == found.code


def test_e2_a_binary_mask_without_its_policy_is_the_resolvers_refusal(tmp_path):
    from cellpatcher.statistics import PreprocessingCheckError

    run = _run(tmp_path, "v08", masks=("Nuclei", "TumorRegion"))
    cell = {"patch_size": 9, "center_on": "bbox_center", "min_area": 1}
    settings = {**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}
    with decoder_spy() as calls, pytest.raises(PreprocessingCheckError) as error:
        run_folder(run.output, settings=_with(settings, "common", matching={"mask_id": "TumorRegion"}))
    assert [issue.code for issue in error.value.issues] == ["A_MASK_NOT_INSTANCES"] and calls.total == 0


# E3 --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["grid", "cell"])
def test_e3_the_entrys_files_are_the_existing_routes_byte_for_byte(tmp_path, mode):
    run = _run(tmp_path)
    settings = GRID
    if mode == "cell":
        cell = {"patch_size": 9, "center_on": "bbox_center", "min_area": 1, "keep_border_objects": False}
        settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    output = tmp_path / "out"
    direct = config_from_settings(json.loads(json.dumps(settings)), mode)
    direct.common.preprocessing_run, direct.common.output_dir = str(run.output), str(output)
    if mode == "cell":
        direct.cell = dataclasses.replace(direct.cell, exclude_border=True)
    run_patching_condition_repeat_tree(run.experiment, config=direct, mask_root_path=run.masks, combine_metadata=True)
    output.rename(tmp_path / "direct")

    result = run_folder(run.output, output, settings=settings)
    added = {"morphobricks_entry.json", SETTINGS_FILE}
    assert set(_files(output)) - added == set(_files(tmp_path / "direct"))
    for name in _files(tmp_path / "direct"):
        assert filecmp.cmp(output / name, tmp_path / "direct" / name, shallow=False), name
    assert result.record["outputs"][SETTINGS_FILE]


def test_e3_an_auto_patch_size_cuts_at_the_runs_fitted_crop_extent(tmp_path):
    from morphobricks_preprocessing.run_inputs import RunInputs

    from cellpatcher.object_extent import fit_max_object_extent

    run = _run(tmp_path)
    fit = fit_max_object_extent(RunInputs.open(run.output), ["Cells"])["Cells"]
    cell = {"patch_size": fit.extent, "center_on": "bbox_center", "min_area": 1}
    settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    fixed = run_folder(run.output, tmp_path / "fixed", settings=settings)
    auto = run_folder(run.output, tmp_path / "auto", settings=_with(settings, "cell", patch_size="auto"))
    assert set(_files(auto.output)) == set(_files(fixed.output))
    for name in set(_files(fixed.output)) - {"run_config.json", SETTINGS_FILE, "morphobricks_entry.json"}:
        assert filecmp.cmp(auto.output / name, fixed.output / name, shallow=False), name
    written = json.loads((auto.output / "run_config.json").read_text(encoding="utf-8"))
    expected = json.loads((fixed.output / "run_config.json").read_text(encoding="utf-8"))
    for data in (written, expected):
        data["common"].pop("output_dir")
    assert written.pop("patch_size_fit") == {"setting": "auto", "object_set": "Cells", **fit.record()}
    assert written == expected and written["cell"]["patch_size"] == fit.extent  # it loads back as the run cut
    settings_used = (auto.output / SETTINGS_FILE).read_text(encoding="utf-8")
    assert 'patch_size = "auto"' in settings_used
    recorded = auto.record["settings"]
    assert recorded["cell.patch_size"] == {
        "value": "auto",
        "source": "given",
        "equals_default": True,
        "affects_values": True,
    }
    assert recorded["cell.patch_size_fitted"] == {
        "value": fit.extent,
        "source": "fitted",
        "affects_values": True,
        "fit": {"object_set": "Cells", **fit.record()},
    }


# E4 --------------------------------------------------------------------------------------------


def test_e4_a_call_without_settings_names_every_missing_one_at_once(tmp_path):
    run = _run(tmp_path)
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings={"settings_version": 1, "grid": {}})
    assert error.value.code == "ENTRY_SETTING_MISSING"
    for key in ("grid.tile_size", "grid.overlap", "common.z_policy", "common.normalization"):
        assert key in str(error.value)
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings={"settings_version": 1, "common": {}})
    assert error.value.code == "ENTRY_SETTING_MISSING" and "mode" in str(error.value)


def test_e4_settings_written_for_the_folder_then_filled_reproduce_the_run(tmp_path, certain):
    run = _run(tmp_path)
    path = tmp_path / "cell.toml"
    assert main(["settings", "-o", str(path), "--mode", "cell", "--run-folder", str(run.output)]) == 0
    text = path.read_text(encoding="utf-8")
    assert 'patch_size = "auto"' in text and "Spec default: ADR 0007" in text  # auto: the run's crop extent
    assert "<CHOOSE:" in text
    assert main(["run", str(run.output), "--settings", str(path)]) == 1  # a placeholder left: missing
    path.write_text(text.replace("matching = {}", 'matching = {mask_id = "Cells"}'), encoding="utf-8")
    assert main(["run", str(run.output), "--settings", str(path)]) == 0
    first = run.output.parent / f"{run.output.name}__cellpatcher"
    assert (first / SETTINGS_FILE).is_file()
    again = run_folder(run.output, settings=first)  # an earlier output's settings, source "record"
    assert again.reused and again.output == first
    with pytest.raises(FileExistsError):
        entry_module_cli_settings(path, run)


def entry_module_cli_settings(path, run):
    from cellpatcher.cli import _parser, _write_settings

    _write_settings(_parser().parse_args(["settings", "-o", str(path), "--mode", "grid"]))


# E5 --------------------------------------------------------------------------------------------


def test_e5_every_setting_is_declared_and_only_the_spec_defaults_have_a_default():
    full = declaration()
    fields = {f"common.{f.name}" for f in dataclasses.fields(CommonConfig)} | {f"common.{n}" for n in SUB_TABLES}
    for section, config in (
        ("cell", CellConfig),
        ("grid", GridConfig),
        ("random", RandomConfig),
        ("whole_fov", WholeFOVConfig),
    ):
        fields |= {f"{section}.{f.name}" for f in dataclasses.fields(config)}
    assert set(full.settings) == fields | {"cell.keep_border_objects"}
    defaulted = {key for key, declared in full.settings.items() if declared.spec_default is not None}
    assert defaulted == {"cell.keep_border_objects"}
    assert set(default_settings()) - {"settings_version"} == {"common", "cell", "grid", "random", "whole_fov"}


def test_e5_a_run_given_only_the_required_settings_records_the_others_spec_default(tmp_path):
    run = _run(tmp_path)
    cell = {"patch_size": 9, "center_on": "bbox_center", "min_area": 1}
    settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    result = run_folder(run.output, settings=settings, check=True)
    assert result.record["settings"]["cell.keep_border_objects"]["source"] == "spec_default"
    assert not result.output.exists()  # check: nothing written
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=_with(settings, "cell", exclude_border=False), check=True)
    assert error.value.code == "ENTRY_SETTING_INVALID" and "keep_border_objects" in str(error.value)


def test_e5_a_patch_size_is_an_integer_or_auto(tmp_path):
    run = _run(tmp_path)
    cell = {"patch_size": "big", "center_on": "bbox_center", "min_area": 1}
    settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    with decoder_spy() as calls, pytest.raises(EntryError) as error:
        run_folder(run.output, settings=settings, check=True)
    assert error.value.code == "ENTRY_SETTING_INVALID" and "cell.patch_size" in str(error.value)
    assert "auto" in str(error.value) and calls.total == 0
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=_with(settings, "cell", patch_size=2.5), check=True)
    assert error.value.code == "ENTRY_SETTING_INVALID" and "integer" in str(error.value)
    result = run_folder(run.output, settings=_with(settings, "cell", patch_size="auto"), check=True)
    assert result.record["settings"]["cell.patch_size_fitted"]["value"] >= 1 and not result.output.exists()
    assert "cell.patch_size_fitted" not in declaration("cell").settings  # a fitted value, never a setting


# E6 --------------------------------------------------------------------------------------------


def test_e6_a_rerun_reuses_and_another_setting_is_refused(tmp_path, certain):
    run = _run(tmp_path)
    first = run_folder(run.output, settings=GRID)
    with decoder_spy() as calls:
        again = run_folder(run.output, settings=GRID)
    assert again.reused and calls.total == 0 and again.record == first.record
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=_with(GRID, "grid", tile_size=16))
    assert error.value.code == "ENTRY_OUTPUT_EXISTS" and "settings.grid.tile_size" in str(error.value)
    (first.output / "extra.txt").write_text("x")
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=GRID)
    assert error.value.code == "ENTRY_OUTPUT_INCOMPLETE"


def test_e6_an_uncertain_identity_computes_once_and_is_never_reused(tmp_path):
    run = _run(tmp_path)
    first = run_folder(run.output, settings=GRID)
    if first.record["brick"]["uncertain"] is None:
        pytest.skip("an installed, verified CellPatcher: its identity is certain")
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=GRID)
    assert error.value.code == "ENTRY_IDENTITY_UNCERTAIN"


def test_e6_an_output_inside_the_run_folder_is_refused(tmp_path):
    run = _run(tmp_path)
    with pytest.raises(EntryError) as error:
        run_folder(run.output, run.output / "patches", settings=GRID)
    assert error.value.code == "ENTRY_OUTPUT_PLACE"


def test_a_failed_run_leaves_no_output(tmp_path, monkeypatch):
    run = _run(tmp_path)

    def broken(*_, **__):
        raise RuntimeError("stopped")

    monkeypatch.setattr("cellpatcher.orchestration.run_patching_condition_repeat_tree", broken)
    with pytest.raises(RuntimeError):
        run_folder(run.output, settings=GRID)
    assert not list(run.output.parent.glob("*__cellpatcher"))
    shutil.rmtree(run.output.parent / "nothing", ignore_errors=True)
    assert entry_module.BRICK_ID == "cellpatcher"


def test_e6_an_auto_patch_size_reuses_and_a_changed_fit_is_another_output(tmp_path, certain, monkeypatch):
    import cellpatcher.object_extent as object_extent

    run = _run(tmp_path)
    cell = {"patch_size": "auto", "center_on": "bbox_center", "min_area": 1}
    settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    first = run_folder(run.output, settings=settings)
    again = run_folder(run.output, settings=settings)
    assert again.reused and again.record == first.record
    assert run_folder(run.output, settings=first.output).reused  # the earlier output's settings: "auto" again
    fitted = first.record["settings"]["cell.patch_size_fitted"]["value"]
    with pytest.raises(EntryError) as error:  # "auto" is not its fitted value given as an integer
        run_folder(run.output, settings=_with(settings, "cell", patch_size=fitted))
    assert error.value.code == "ENTRY_OUTPUT_EXISTS" and "settings.cell.patch_size" in str(error.value)
    real = object_extent.fit_max_object_extent

    def larger(*args, **kwargs):
        return {name: dataclasses.replace(fit, extent=fit.extent + 1) for name, fit in real(*args, **kwargs).items()}

    monkeypatch.setattr(object_extent, "fit_max_object_extent", larger)
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=settings)
    assert error.value.code == "ENTRY_OUTPUT_EXISTS" and "settings.cell.patch_size_fitted" in str(error.value)


def _sized_run(tmp_path):
    """One 32x32 image and its Cells mask: a 3x3 (area 9) and a 6x6 (36) interior object, and a
    5x10 object (50) on the left border."""
    import numpy as np

    from cellpatcher.io import write_array
    from tests.helpers import TEST_IDS, preprocess

    images, masks = tmp_path / "images", tmp_path / "masks"
    write_array(images / "img.tif", np.arange(32 * 32, dtype=np.uint16).reshape(32, 32), axes="YX")
    labels = np.zeros((32, 32), dtype=np.uint16)
    labels[4:7, 20:23] = 1
    labels[20:26, 20:26] = 2
    labels[10:20, 0:5] = 3
    write_array(masks / "cell masks" / "img.tif", labels, axes="YX")
    return preprocess(images, masks=masks, ids={**TEST_IDS, "cell masks": "Cells"})


@pytest.mark.parametrize(
    ("changes", "extent", "n_objects"),
    [
        ({}, 6, 2),  # FP3's interior objects
        ({"keep_border_objects": True}, 10, 3),  # the border object is kept: it sets the side
        ({"max_area": 20}, 3, 1),  # the 6x6 object is left out by the run
        ({"keep_border_objects": True, "min_area": 40}, 10, 1),
    ],
)
def test_e3_an_auto_patch_size_fits_the_objects_the_run_keeps(tmp_path, changes, extent, n_objects):
    # Owner decision B1 Q14 (2 December 2026): the border and area settings of the run.
    output = _sized_run(tmp_path)
    cell = {"patch_size": "auto", "center_on": "bbox_center", "min_area": 1, **changes}
    settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    result = run_folder(output, tmp_path / "auto", settings=settings)
    fit = result.record["settings"]["cell.patch_size_fitted"]
    assert (fit["value"], fit["fit"]["n_objects"]) == (extent, n_objects)
    fixed = run_folder(output, tmp_path / "fixed", settings=_with(settings, "cell", patch_size=extent))
    for name in set(_files(fixed.output)) - {"run_config.json", SETTINGS_FILE, "morphobricks_entry.json"}:
        assert filecmp.cmp(result.output / name, fixed.output / name, shallow=False), name


def test_e3_an_auto_patch_size_with_no_object_kept_is_fit_no_object(tmp_path):
    from morphobricks_preprocessing import FitError

    output = _sized_run(tmp_path)
    cell = {"patch_size": "auto", "center_on": "bbox_center", "min_area": 40}
    settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    with pytest.raises(FitError) as error:
        run_folder(output, settings=settings)
    assert error.value.code == "FIT_NO_OBJECT"
    assert not list(output.parent.glob("*__cellpatcher"))


def test_e6_a_changed_border_or_area_setting_with_auto_is_another_output(tmp_path, certain):
    output = _sized_run(tmp_path)
    cell = {"patch_size": "auto", "center_on": "bbox_center", "min_area": 1}
    settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    assert not run_folder(output, settings=settings).reused
    assert run_folder(output, settings=settings).reused
    with pytest.raises(EntryError) as error:
        run_folder(output, settings=_with(settings, "cell", keep_border_objects=True))
    assert error.value.code == "ENTRY_OUTPUT_EXISTS"
    assert "settings.cell.patch_size_fitted" in str(error.value) and "keep_border_objects" in str(error.value)


def test_exit_status_3_is_a_written_output_with_failed_images_and_cellpatcher_stops_at_one(
    tmp_path, certain, monkeypatch, capsys
):
    # ADR 0007: 0 done/reused/checked, 1 refused (nothing written), 3 written with failed images.
    from morphobricks_preprocessing import EntryResult

    from cellpatcher.strategies import CellSegmentationStrategy

    run = _run(tmp_path)
    cell = {"patch_size": 9, "center_on": "bbox_center", "min_area": 1}
    settings = _with({**{k: v for k, v in GRID.items() if k != "grid"}, "cell": cell}, "common", matching=CELLS)
    path = tmp_path / "cell.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    output = run.output.parent / f"{run.output.name}__cellpatcher"
    real, calls = CellSegmentationStrategy.generate_regions, []

    def second_image_fails(self, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("this image cannot be patched")
        return real(self, **kwargs)

    with monkeypatch.context() as patched:  # the route stops at the failing image: refused, nothing written
        patched.setattr(CellSegmentationStrategy, "generate_regions", second_image_fails)
        assert main(["run", str(run.output), "--settings", str(path)]) == 1
    assert len(calls) == 2 and not output.exists()
    assert "this image cannot be patched" in capsys.readouterr().err
    assert main(["run", str(run.output), "--settings", str(path)]) == 0
    assert json.loads((output / "morphobricks_entry.json").read_text())["execution"] == {"failed_images": []}
    assert main(["run", str(run.output), "--settings", str(path)]) == 0  # reused

    def failed(reused):
        record = {"execution": {"failed_images": ["CTRL/rep1/img1.tif"]}}
        return lambda *_, **__: EntryResult(output, reused, record)

    monkeypatch.setattr(entry_module, "run_folder", failed(False))
    assert main(["run", str(run.output), "--settings", str(path)]) == 3
    monkeypatch.setattr(entry_module, "run_folder", failed(True))
    assert main(["run", str(run.output), "--settings", str(path)]) == 0  # a reused output is 0


@pytest.mark.parametrize("scope", ["fov", "plane", "biological_repeat"])
def test_the_entry_normalizes_at_a_table_scope_as_the_existing_route(tmp_path, scope):
    """The entry sets no normalization path: the file run reads the run's table and folders (was refused)."""
    run = _run(tmp_path)
    settings = _with(GRID, "common", normalization={"enabled": True, "scope": scope})
    output = tmp_path / "out"
    direct = config_from_settings(json.loads(json.dumps(settings)), "grid")
    direct.common.preprocessing_run, direct.common.output_dir = str(run.output), str(output)
    run_patching_condition_repeat_tree(run.experiment, config=direct, mask_root_path=run.masks, combine_metadata=True)
    output.rename(tmp_path / "direct")

    run_folder(run.output, output, settings=settings)
    for name in _files(tmp_path / "direct"):
        assert filecmp.cmp(output / name, tmp_path / "direct" / name, shallow=False), name


def test_settings_for_gives_the_settings_a_file_gives(tmp_path):
    """A config's entry settings are recorded as the same settings written in a file (tuples become lists)."""
    from cellpatcher.entry import settings_for

    run = _run(tmp_path)
    config = config_from_settings(json.loads(json.dumps(GRID)), "grid")
    mine = run_folder(run.output, tmp_path / "a", settings=settings_for(config), check=True)
    theirs = run_folder(run.output, tmp_path / "b", settings=json.loads(json.dumps(settings_for(config))), check=True)
    assert mine.record["settings"] == theirs.record["settings"]


@pytest.mark.parametrize("mode", ["grid", "whole_fov"])
def test_the_settings_file_the_command_line_writes_is_one_it_runs(tmp_path, mode):
    """``settings -o FILE --mode MODE`` (without a run folder) writes no recorded fact: ``run`` takes it as written."""
    run = _run(tmp_path)
    path = tmp_path / "settings.toml"
    assert main(["settings", "-o", str(path), "--mode", mode]) == 0
    assert main(["run", str(run.output), "--settings", str(path), "--output", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "patches.csv").is_file()
