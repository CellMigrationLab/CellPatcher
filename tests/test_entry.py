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
from cellpatcher.entry import SETTINGS_FILE, declaration
from cellpatcher.orchestration import patch_run
from cellpatcher.settings import config_from_settings, default_settings, load_settings

SECTIONS = ("common", "entry", "cell", "grid", "random", "whole_fov")

CELLS = {"mask_id": "Cells"}
VALID = Path(__file__).parent / "spec_fixtures" / "fixtures" / "valid"
GRID = {"settings_version": 1, "common": {"mode": "grid"}, "grid": {"tile_size": 8}}
"""A run's settings as a person writes them: what differs from the defaults (and the mode)."""


def _cell(**cell):
    """Cell settings on the run's Cells mask; a 9 px side unless *cell* says otherwise.

    Each key goes to its section: the border to ``[common]``, the choice of objects to ``[entry]`` (Spec ADR 0013).
    """
    values = {"patch_size": 9, "center_on": "bbox_center", "min_area": 1, **cell}
    common = {"mode": "cell", **{key: values.pop(key) for key in ("keep_border_objects",) if key in values}}
    own = ("mask_id", "object_set", "binary_mask_policy")
    entry = {**CELLS, **{key: values.pop(key) for key in own if key in values}}
    return {"settings_version": 1, "common": common, "entry": entry, "cell": values}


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
    assert "not a setting" in str(error.value)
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
    settings = _cell(mask_id="TumorRegion")
    with decoder_spy() as calls, pytest.raises(PreprocessingCheckError) as error:
        run_folder(run.output, settings=settings)
    assert [issue.code for issue in error.value.issues] == ["A_MASK_NOT_INSTANCES"] and calls.total == 0


# E3 --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["grid", "cell"])
def test_e3_the_entrys_files_are_the_existing_routes_byte_for_byte(tmp_path, mode):
    run = _run(tmp_path)
    settings = GRID if mode == "grid" else _cell(keep_border_objects=False)
    output = tmp_path / "out"
    direct = config_from_settings(load_settings(settings))
    direct.common.preprocessing_run, direct.common.output_dir = str(run.output), str(output)
    direct.export.enabled = True
    if mode == "cell":
        assert direct.cell.exclude_border
    patch_run(run.experiment, config=direct, masks_root=run.masks)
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
    settings = _cell(patch_size=fit.extent)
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


def test_e4_the_settings_left_out_are_the_defaults_and_a_missing_conditional_one_is_named(tmp_path):
    run = _run(tmp_path)
    result = run_folder(run.output, settings={"common": {"mode": "grid"}}, check=True)
    tile = result.record["settings"]["grid.tile_size"]
    assert tile["value"] == default_settings()["grid"]["tile_size"] and tile["source"] == "brick_default"
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings={"common": {"mode": "grid", "t_policy": "select"}}, check=True)
    assert error.value.code == "ENTRY_SETTING_INVALID" and "needs t_index" in str(error.value)
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings={"common": {"mode": "tiles"}}, check=True)
    assert error.value.code == "ENTRY_SETTING_INVALID" and "mode must be one of" in str(error.value)


def test_e4_the_settings_file_written_then_changed_reproduces_the_run(tmp_path, certain, capsys):
    run = _run(tmp_path)
    path = tmp_path / "cell.toml"
    assert main(["settings", "-o", str(path)]) == 0
    text = path.read_text(encoding="utf-8")
    assert 'mode = "cell"' in text and 'patch_size = "auto"' in text  # auto: the run's crop extent
    assert "keep_border_objects = false" in text and "# max_area =" in text  # every setting, the off ones too
    off_mask_id = "# mask_id =   (off: uncomment and set a value to use it)"
    path.write_text(text.replace(off_mask_id, 'mask_id = "Cells"'), encoding="utf-8")
    assert main(["run", str(run.output), "--settings", str(path)]) == 0
    first = run.output.parent / f"{run.output.name}__cellpatcher"
    assert (first / SETTINGS_FILE).is_file() and (first / "images.csv").is_file()
    assert capsys.readouterr().err.splitlines()[-1] == f"Open first: {first / 'images.csv'}"
    again = run_folder(run.output, settings=first)  # an earlier output's settings, source "record"
    assert again.reused and again.output == first
    with pytest.raises(FileExistsError):
        entry_module_cli_settings(path, run)


def entry_module_cli_settings(path, run):
    from cellpatcher.cli import _parser, _write_settings

    _write_settings(_parser().parse_args(["settings", "-o", str(path), "--mode", "grid"]))


def test_set_changes_the_settings_file_and_the_mode(tmp_path):
    run = _run(tmp_path)
    path = tmp_path / "settings.toml"
    assert main(["settings", "-o", str(path)]) == 0
    changes = [
        'common.mode="grid"', "grid.tile_size=8", "common.normalization.enabled=true",
        'common.normalization.scope="fov"'
    ]
    arguments = [a for change in changes for a in ("--set", change)]
    assert main(["run", str(run.output), "--settings", str(path), "--output", str(tmp_path / "a"), *arguments]) == 0
    settings = _with(GRID, "common", normalization={"enabled": True, "scope": "fov"})
    run_folder(run.output, tmp_path / "b", settings=settings)
    for name in set(_files(tmp_path / "b")) - {"run_config.json", "morphobricks_entry.json", SETTINGS_FILE}:
        assert filecmp.cmp(tmp_path / "a" / name, tmp_path / "b" / name, shallow=False), name
    a, b = (load_settings(tmp_path / name / SETTINGS_FILE) for name in "ab")
    assert a == b  # the marks "# default" alone differ


# E5 --------------------------------------------------------------------------------------------


def test_e5_every_setting_of_the_file_is_declared():
    full = declaration()
    settings = default_settings()
    declared = {f"{section}.{key}" for section in SECTIONS for key in settings[section]}
    off = {"common.z_index", "common.t_index", "entry.object_set", "entry.mask_id", "cell.max_area",
           "entry.binary_mask_policy", "random.min_mask_fraction"}
    assert set(full.settings) == declared | off
    assert set(settings) - {"settings_version", "mode"} == set(SECTIONS)


def test_e5_the_border_setting_is_keep_border_objects(tmp_path):
    run = _run(tmp_path)
    result = run_folder(run.output, settings=_cell(), check=True)
    assert result.record["settings"]["common.keep_border_objects"]["value"] is False
    assert not result.output.exists()  # check: nothing written
    settings = _cell()
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=_with(settings, "cell", exclude_border=False), check=True)
    assert error.value.code == "ENTRY_SETTING_INVALID" and "keep_border_objects" in str(error.value)


def test_e5_a_patch_size_is_an_integer_or_auto(tmp_path):
    run = _run(tmp_path)
    settings = _cell(patch_size="big")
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

    monkeypatch.setattr("cellpatcher.orchestration.patch_run", broken)
    with pytest.raises(RuntimeError):
        run_folder(run.output, settings=GRID)
    assert not list(run.output.parent.glob("*__cellpatcher"))
    shutil.rmtree(run.output.parent / "nothing", ignore_errors=True)
    assert entry_module.BRICK_ID == "cellpatcher"


def test_e6_an_auto_patch_size_reuses_and_a_changed_fit_is_another_output(tmp_path, certain, monkeypatch):
    import cellpatcher.object_extent as object_extent

    run = _run(tmp_path)
    settings = _cell(patch_size="auto")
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
    settings = _cell(patch_size="auto", **changes)
    result = run_folder(output, tmp_path / "auto", settings=settings)
    fit = result.record["settings"]["cell.patch_size_fitted"]
    assert (fit["value"], fit["fit"]["n_objects"]) == (extent, n_objects)
    fixed = run_folder(output, tmp_path / "fixed", settings=_with(settings, "cell", patch_size=extent))
    for name in set(_files(fixed.output)) - {"run_config.json", SETTINGS_FILE, "morphobricks_entry.json"}:
        assert filecmp.cmp(result.output / name, fixed.output / name, shallow=False), name


def test_e3_an_auto_patch_size_with_no_object_kept_is_fit_no_object(tmp_path):
    from morphobricks_preprocessing import FitError

    output = _sized_run(tmp_path)
    settings = _cell(patch_size="auto", min_area=40)
    with pytest.raises(FitError) as error:
        run_folder(output, settings=settings)
    assert error.value.code == "FIT_NO_OBJECT"
    assert not list(output.parent.glob("*__cellpatcher"))


def test_e6_a_changed_border_or_area_setting_with_auto_is_another_output(tmp_path, certain):
    output = _sized_run(tmp_path)
    settings = _cell(patch_size="auto")
    assert not run_folder(output, settings=settings).reused
    assert run_folder(output, settings=settings).reused
    with pytest.raises(EntryError) as error:
        run_folder(output, settings=_with(settings, "common", keep_border_objects=True))
    assert error.value.code == "ENTRY_OUTPUT_EXISTS"
    assert "settings.cell.patch_size_fitted" in str(error.value) and "keep_border_objects" in str(error.value)


def test_exit_status_3_is_a_written_output_with_failed_images_and_cellpatcher_stops_at_one(
    tmp_path, certain, monkeypatch, capsys
):
    # ADR 0007: 0 done/reused/checked, 1 refused (nothing written), 3 written with failed images.
    from morphobricks_preprocessing import EntryResult

    from cellpatcher.strategies import CellSegmentationStrategy

    run = _run(tmp_path)
    settings = _cell()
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
    direct = config_from_settings(load_settings(settings))
    direct.common.preprocessing_run, direct.common.output_dir = str(run.output), str(output)
    direct.export.enabled = True
    patch_run(run.experiment, config=direct, masks_root=run.masks)
    output.rename(tmp_path / "direct")

    run_folder(run.output, output, settings=settings)
    for name in _files(tmp_path / "direct"):
        assert filecmp.cmp(output / name, tmp_path / "direct" / name, shallow=False), name


def test_a_configs_settings_are_recorded_as_the_same_settings_written_in_a_file(tmp_path):
    """Tuples become lists: a config's settings and a file's are one record."""
    from cellpatcher.settings import settings_from_config

    run = _run(tmp_path)
    config = config_from_settings(load_settings(GRID))
    mine = run_folder(run.output, tmp_path / "a", settings=settings_from_config(config), check=True)
    theirs = run_folder(run.output, tmp_path / "b", settings=GRID, check=True)
    assert mine.record["identity"] == theirs.record["identity"]


@pytest.mark.parametrize("mode", ["grid", "whole_fov"])
def test_the_settings_file_the_command_line_writes_is_one_it_runs(tmp_path, mode):
    """``settings -o FILE --mode MODE`` writes a file ``run`` takes as written."""
    run = _run(tmp_path)
    path = tmp_path / "settings.toml"
    assert main(["settings", "-o", str(path), "--mode", mode]) == 0
    assert main(["run", str(run.output), "--settings", str(path), "--output", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "patches.csv").is_file()


def test_an_earlier_output_without_common_mode_is_refused_naming_it(tmp_path, monkeypatch):
    # An output of v0.10.0 recorded no common.mode: refused with the entry's code, never a KeyError.
    import morphobricks_preprocessing.entry_record as entry_record

    run = _run(tmp_path)
    first = run_folder(run.output, settings=_with(default_settings("grid"), "grid", tile_size=64),
                       output=tmp_path / "first")
    record = json.loads((first.output / "morphobricks_entry.json").read_text(encoding="utf-8"))
    recorded = {key: value["value"] for key, value in record["settings"].items() if key != "common.mode"}
    monkeypatch.setattr(entry_record, "recorded_settings", lambda record: recorded)
    with pytest.raises(EntryError, match="ENTRY_SETTING_INVALID.*common.mode"):
        run_folder(run.output, settings=first.output, output=tmp_path / "again")


@pytest.mark.parametrize("changes", [
    ["grid.tile_size={a=1}", "grid.tile_size.a=2"],
    ["grid.tile_size.a=2", "grid.tile_size={a=1}"],
])
def test_set_refuses_a_key_that_is_both_a_value_and_a_table(changes):
    from cellpatcher.cli import changes_of

    with pytest.raises(ValueError, match="also set by"):
        changes_of(changes)


def test_set_is_strict_toml_and_names_every_bad_item(tmp_path, capsys):
    """``--set common.mode=fov`` (unquoted) is refused, never taken as text; every bad item is named."""
    run = _run(tmp_path)
    arguments = ["check", str(run.output), "--set", "common.mode=fov", "--set", "x"]
    assert main(arguments) == 1
    refusal = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert refusal["code"] == "ENTRY_SETTING_INVALID"
    assert len(refusal["subjects"]) == 2


def test_set_with_an_earlier_output_is_a_coded_refusal(tmp_path, capsys):
    """``--set`` changes a settings file, never a recorded run (review jy, S3)."""
    run = _run(tmp_path)
    arguments = ["check", str(run.output), "--settings", str(tmp_path), "--set", "grid.tile_size=64"]
    assert main(arguments) == 1
    refusal = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert (refusal["code"], refusal["subjects"]) == ("ENTRY_SETTING_INVALID", ["--set"])


def test_a_written_settings_file_gets_the_umask_mode(tmp_path):
    """A new settings file is ``0666 & ~umask`` (owner D3), not a temporary file's 0600."""
    import os
    import sys

    from cellpatcher import _brick_settings

    path = tmp_path / "s.toml"
    old = os.umask(0o027)
    try:
        _brick_settings.save_settings({"settings_version": 1}, path)
    finally:
        os.umask(old)
    mode = path.stat().st_mode & 0o777
    if sys.platform == "win32":  # Windows has no group or other bits: a writable file reports 0o666
        assert mode & 0o200
    else:
        assert mode == 0o640


def test_the_notebook_card_refuses_another_cards_mode(monkeypatch, tmp_path):
    pytest.importorskip("ipywidgets", reason="the notebook extra installs ipywidgets")
    import morphobricks_preprocessing.notebook_entry_card as card_module

    from cellpatcher.notebook_entry import entry_card

    monkeypatch.setattr(card_module, "entry_card", lambda declared, run, notebook_device=None: run)
    run = entry_card("cell")
    with pytest.raises(ValueError, match="cell mode; common.mode 'grid'"):
        run(tmp_path, tmp_path / "out", {"common": {"mode": "grid"}}, True)


def test_a_refusal_is_text_first_and_the_json_object_is_the_last_line(tmp_path, capsys):
    """A person reads the text; an agent or script reads the last line (Spec ADR 0007)."""
    from morphobricks_preprocessing import refusal_text

    assert main(["check", str(tmp_path / "missing")]) == 1
    captured = capsys.readouterr()
    *before, last = captured.err.splitlines()
    refusal = json.loads(last)
    assert {"code", "message", "fix", "subjects"} <= set(refusal) and captured.out == ""
    assert before == refusal_text(last).splitlines() and before[0] == f"Refused: {refusal['code']}"
