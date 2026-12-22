"""CellPatcher's consumer manifest and its own guard (Spec ADR 0009; Z-stack plan step Z6).

CellPatcher declares ``volume_support = "none"`` and ``mixed_volume_support = false`` in
``morphobricks_consumer.toml``. The file passes preprocessing's own validator, is shipped as package data under the
``morphobricks.consumers`` entry point, and every route that opens a run refuses, before any pixel or mask is read,
a run with a Z-stack (ADR 0009, *The consumer's own runtime guards*): ``R_CONSUMER_DIMENSIONS_NOT_ALLOWED``.

The pinned preprocessing still refuses to describe a Z-stack, so no run holding one can be written yet. As in
MorphoFeature's guard tests, a real clean 2-D run is used and ``RunInputs.fovs()`` reports a depth for chosen
images: the run a preprocessing with the gate open would hand over. Any read of pixels or masks fails the test.
"""

from __future__ import annotations

import ast
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from morphobricks_preprocessing import ConsumerDimensionsNotAllowedError, RunInputs
from morphobricks_preprocessing.consumer_manifest import read_manifest_bytes

from cellpatcher import CellPatcherConfig, cli, consumer_guard
from cellpatcher.entry import config_for, run_folder
from cellpatcher.file_runs import validate_image_and_mask_folders
from cellpatcher.notebook_session import summarize_run
from cellpatcher.orchestration import patch_run
from cellpatcher.run_open import load_plane_statistics, open_run
from tests.helpers import make_clean_run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "gates"))
import equivalence  # noqa: E402  (the Spec's, vendored in tools/gates)

ROOT = Path(__file__).resolve().parents[1]
CODE = "R_CONSUMER_DIMENSIONS_NOT_ALLOWED"
READS = ("read_plane", "read_window", "read_image", "read_mask", "read_mask_window", "read_objects")
"""The ``RunInputs`` reads of pixels and masks: none may happen before a refusal."""
SETTINGS = {"settings_version": 1, "common": {"mode": "grid"}}


def _manifest_bytes() -> bytes:
    return (ROOT / "src" / "cellpatcher" / consumer_guard.MANIFEST_FILE).read_bytes()


def test_the_manifest_passes_preprocessings_validator_and_declares_the_owners_rules():
    reading = read_manifest_bytes(_manifest_bytes())
    assert reading.ok, [issue.text() for issue in reading.errors]
    assert reading.manifest.consumer == consumer_guard.CONSUMER_ID == "cellpatcher"
    assert dict(reading.manifest.dimensions) == {
        "multichannel_support": True,
        "rgb_support": True,
        "time_support": True,
        "volume_support": "none",
        "mixed_volume_support": False,
        "requires_calibration": [],
    }
    assert consumer_guard.dimensions() == dict(reading.manifest.dimensions)  # the guard reads the same file


def test_the_manifest_is_package_data_behind_the_consumer_entry_point():
    """``setup.py`` is authoritative (``pyproject.toml`` holds tool settings only)."""
    tree = ast.parse((ROOT / "setup.py").read_text(encoding="utf-8"))
    (call,) = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "setup"]
    given = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords
             if keyword.arg in {"package_data", "entry_points"}}
    assert given["entry_points"]["morphobricks.consumers"] == ["cellpatcher = cellpatcher"]
    assert consumer_guard.MANIFEST_FILE in given["package_data"]["cellpatcher"]


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory):
    """Return a clean run of two 2-D, two-channel images (``ctrl/rep1/a``, ``ctrl/rep1/b``) with a mask type."""
    return make_clean_run(tmp_path_factory.mktemp("planes"), axes="CYX", shape=(2, 32, 40), mask_types=("Cells",))


@pytest.fixture
def run(clean) -> Path:
    return clean.output


@pytest.fixture
def names(run) -> list[str]:
    return [fov.relative_path for fov in RunInputs.open(run).fovs()]


@pytest.fixture
def stacked(monkeypatch: pytest.MonkeyPatch) -> object:
    """Return ``stacked(depths)``: ``RunInputs.fovs()`` then gives those images that many Z planes.

    Every read of pixels or masks fails the test.
    """
    real_fovs = RunInputs.fovs
    for name in READS:
        monkeypatch.setattr(RunInputs, name, _no_read(name), raising=False)

    def apply(depths: dict[str, int]) -> None:
        def fovs(self: RunInputs) -> list:
            return [
                replace(fov, z_count=depths[fov.relative_path], axes=f"Z{fov.axes}", roles=("Z", *fov.roles))
                if fov.relative_path in depths
                else fov
                for fov in real_fovs(self)
            ]

        monkeypatch.setattr(RunInputs, "fovs", fovs)

    return apply


def _no_read(name: str) -> object:
    def refuse(*args: object, **kwargs: object) -> None:
        pytest.fail(f"RunInputs.{name} was called before the consumer guard refused the run")

    return refuse


def _refused(call: object) -> ConsumerDimensionsNotAllowedError:
    with pytest.raises(ConsumerDimensionsNotAllowedError) as caught:
        call()
    assert caught.value.code == CODE
    return caught.value


def test_a_plane_run_passes(run):
    inputs = RunInputs.open(run)
    assert consumer_guard.check_run(inputs) is inputs
    assert open_run(run).output_folder == inputs.output_folder


def test_a_run_of_z_stacks_is_refused_naming_every_image(run, names, stacked):
    stacked(dict.fromkeys(names, 5))
    text = str(_refused(lambda: consumer_guard.check_run(RunInputs.open(run))))
    assert "cellpatcher cannot use this run" in text and all(name in text for name in names)


def test_a_mixed_run_is_refused_naming_the_stack(run, names, stacked):
    stacked({names[0]: 4})
    text = str(_refused(lambda: consumer_guard.check_run(RunInputs.open(run))))
    assert names[0] in text


def test_the_run_folder_entry_refuses_before_settings_reuse_or_any_read(run, names, stacked, tmp_path):
    stacked(dict.fromkeys(names, 3))
    _refused(lambda: run_folder(run, tmp_path / "out", check=True, settings={}))  # settings are not even looked at
    _refused(lambda: config_for(run, SETTINGS))
    assert not (tmp_path / "out").exists()


def test_the_command_line_refuses_with_the_code_as_its_last_json_line(run, names, stacked, tmp_path, capsys):
    stacked({names[1]: 6})
    settings = tmp_path / "settings.toml"
    assert cli.main(["settings", "-o", str(settings), "--mode", "grid"]) == 0
    for command in ("check", "run"):
        assert cli.main([command, str(run), "--settings", str(settings), "--output", str(tmp_path / "out")]) == 1
        refusal = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
        assert refusal["code"] == CODE
    assert not (tmp_path / "out").exists()


def test_the_python_file_run_routes_refuse_before_any_read(clean, run, names, stacked):
    config = CellPatcherConfig(mode="grid")
    config.common.preprocessing_run = str(run)
    stacked({names[0]: 4})
    _refused(lambda: patch_run(clean.experiment, config=config, masks_root=clean.masks))
    _refused(lambda: validate_image_and_mask_folders(clean.experiment, clean.masks, preprocessing_run=run))


def test_the_normalization_table_routes_refuse_before_any_read(run, names, stacked):
    stacked({names[0]: 4})
    _refused(lambda: load_plane_statistics(run / "plane_histograms.parquet"))
    _refused(lambda: open_run(run))


def test_the_notebook_session_refuses_before_any_read(run, names, stacked):
    stacked({names[1]: 2})
    _refused(lambda: summarize_run(run))


def test_the_notebook_routes_refuse_before_any_read(run, names, stacked):
    pytest.importorskip("ipywidgets")  # the notebook extra: the jobs with it run this test
    from cellpatcher.notebook_ui import CellPatcherNotebook

    stacked({names[1]: 2})
    notebook = CellPatcherNotebook()
    for step in (notebook.welcome, notebook.run_step):
        step()
    notebook.run_folder.value = str(run)
    assert notebook.check_run() is None  # the page shows the refusal, nothing was opened further
    assert CODE in notebook.run_message.value or "cannot use this run" in notebook.run_message.value


CASES = {"planes": {}, "z-stacks": "all", "mixed": "first"}


def test_the_guard_decides_as_preprocessing_applies_the_manifest_it_reads(run, names, stacked, monkeypatch):
    """The two routes of the manifest agree, case by case: preprocessing's check with the rules as its validator
    reads the shipped file (``describe --consumer cellpatcher`` and the run's re-check apply those rules), and
    CellPatcher's own guard."""
    rules = dict(read_manifest_bytes(_manifest_bytes()).manifest.dimensions)
    early, guard = {}, {}
    for case, which in CASES.items():
        monkeypatch.undo()
        stacked({} if not which else dict.fromkeys(names if which == "all" else names[:1], 5))
        inputs = RunInputs.open(run)
        early[case] = equivalence.refusal_of(lambda inputs=inputs: inputs.check_consumer(
            "cellpatcher", volume_support=rules["volume_support"],
            mixed_volume_support=rules["mixed_volume_support"], requires_calibration=rules["requires_calibration"],
        ) or "passes")
        guard[case] = equivalence.refusal_of(lambda inputs=inputs: consumer_guard.check_run(inputs) and "passes")
    assert list(guard.values()).count("passes") == 1  # the cases are not all alike
    equivalence.assert_routes_identical({"preprocessing": early, "cellpatcher guard": guard})


def test_a_plane_run_passes_on_the_entry_and_file_run_routes(clean, run, tmp_path, capsys):
    assert run_folder(run, tmp_path / "out", check=True, settings=SETTINGS).output == tmp_path / "out"
    settings = tmp_path / "settings.toml"
    assert cli.main(["settings", "-o", str(settings), "--mode", "grid"]) == 0
    assert cli.main(["check", str(run), "--settings", str(settings), "--output", str(tmp_path / "cli")]) == 0
    config = CellPatcherConfig(mode="whole_fov")
    config.common.preprocessing_run = str(run)
    assert patch_run(clean.experiment, config=config).patches
    assert summarize_run(run).images
    assert load_plane_statistics(run / "plane_histograms.parquet").records
    assert validate_image_and_mask_folders(clean.experiment, clean.masks, preprocessing_run=run)
