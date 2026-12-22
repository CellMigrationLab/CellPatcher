"""Every coded refusal of ``RunInputs.open`` reaches the person with its own code and message (issue #144).

Before, only the ``RUN_FOLDER_*`` codes, ``A_DESCRIPTION_REQUIRED`` and ``A_DRAFT_REFUSED`` did: any other
code was replaced by CellPatcher's ``preprocessing_run_refused`` and advice to run preprocessing again.
"""

import json

import pytest
from morphobricks_preprocessing.run_inputs import RunInputs, RunInputsError

from cellpatcher import validate_image_and_mask_folders
from cellpatcher.run_open import open_run
from cellpatcher.statistics import PreprocessingCheckError
from tests.helpers import make_clean_run


@pytest.fixture
def run(tmp_path):
    return make_clean_run(tmp_path / "clean", axes="YX", shape=(16, 20), mask_types=("Cells",))


def _edit_manifest(run, change):
    path = run.output / "run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest["experiment_description"])
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _preprocessing_refusal(run, masks_root=None):
    """The refusal of preprocessing itself, which CellPatcher has to pass on."""
    with pytest.raises(RunInputsError) as raised:
        RunInputs.open(run.output, run.experiment, masks_root)
    return raised.value


def _assert_passed_on(refused, expected, run):
    (issue,) = refused.value.issues
    assert (issue.code, issue.message, issue.paths, issue.action) == (
        expected.code, str(expected), (str(run.output),), ""
    )


def test_a_masks_folder_that_is_not_there_keeps_its_code(run, tmp_path):
    gone = tmp_path / "gone"
    expected = _preprocessing_refusal(run, gone)
    assert expected.code == "masks_folder_not_found"
    with pytest.raises(PreprocessingCheckError) as refused:
        validate_image_and_mask_folders(run.experiment, gone, preprocessing_run=run.output)
    _assert_passed_on(refused, expected, run)


def test_a_section_digest_that_is_not_the_descriptions_keeps_its_code(run):
    def change(record):
        digests = record["section_digests"]
        digests[sorted(digests)[0]] = "0" * 64

    _edit_manifest(run, change)
    expected = _preprocessing_refusal(run)
    assert expected.code == "manifest_section_digest_mismatch"
    with pytest.raises(PreprocessingCheckError) as refused:
        open_run(run.output, experiment_root=run.experiment)
    _assert_passed_on(refused, expected, run)


def test_a_refusal_without_a_code_keeps_cellpatchers_code_and_advice(tmp_path, run, monkeypatch):
    def refuse(*args, **kwargs):
        raise RunInputsError("no code here.")

    monkeypatch.setattr(RunInputs, "open", refuse)
    with pytest.raises(PreprocessingCheckError) as refused:
        open_run(run.output)
    (issue,) = refused.value.issues
    assert issue.code == "preprocessing_run_refused" and "no code here." in issue.message
    assert "Run preprocessing again" in issue.action
