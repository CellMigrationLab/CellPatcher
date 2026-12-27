"""A name that is no setting, through the entry: refused with the known names, before anything is computed."""

import json

import pytest
from morphobricks_preprocessing import EntryError
from morphobricks_preprocessing.entry_record import identity_digest

from cellpatcher import run_folder
from cellpatcher.cli import main
from tests.test_entry import GRID, _cell, _run


def test_a_file_and_a_set_with_an_unknown_name_are_refused(tmp_path, capsys):
    run = _run(tmp_path)
    path = tmp_path / "given.toml"
    path.write_text("settings_version = 1\n[cell]\nkeep_border_objects = true\n", encoding="utf-8")
    for given in (["--settings", str(path)], ["--set", "cell.keep_border_objects=true"]):
        assert main(["run", str(run.output), "--output", str(tmp_path / "out"), *given]) == 1
        refusal = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
        assert refusal["code"] == "ENTRY_SETTING_INVALID"
        assert "cell.keep_border_objects is not a setting; known: ['apply_mask'," in refusal["message"]
    assert not (tmp_path / "out").exists()


def test_an_earlier_output_that_records_an_unknown_name_is_refused(tmp_path):
    run = _run(tmp_path)
    first = run_folder(run.output, tmp_path / "first", settings=_cell(keep_border_objects=True)).output
    path = first / "morphobricks_entry.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["settings"]["cell.mask_id"] = record["settings"].pop("entry.mask_id")  # not required: never dropped
    record["identity"] = identity_digest(record)
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(EntryError, match="cell.mask_id: it is not a setting; known: .*entry.mask_id") as error:
        run_folder(run.output, tmp_path / "again", settings=first)
    assert (error.value.code, error.value.subjects) == ("ENTRY_SETTING_INVALID", ("cell.mask_id",))
    assert not (tmp_path / "again").exists()


@pytest.mark.parametrize("mode", ["grid", "cell"])
def test_entry_settings_are_recorded_in_cell_mode_only(tmp_path, mode):
    run = _run(tmp_path)
    settings = GRID if mode == "grid" else _cell()
    settings = {**settings, "entry": {**settings.get("entry", {}), "object_set": "cells"}}
    recorded = set(run_folder(run.output, settings=settings, check=True).record["settings"])
    assert ({key for key in recorded if key.startswith("entry.")} == set()) is (mode == "grid")


def test_a_refusal_is_text_first_and_the_json_object_is_the_last_line(tmp_path, capsys):
    """A person reads the text; an agent or script reads the last line (Spec ADR 0007)."""
    from morphobricks_preprocessing import refusal_text

    assert main(["check", str(tmp_path / "missing")]) == 1
    captured = capsys.readouterr()
    *before, last = captured.err.splitlines()
    refusal = json.loads(last)
    assert {"code", "message", "fix", "subjects"} <= set(refusal) and captured.out == ""
    assert before == refusal_text(last).splitlines() and before[0] == f"Refused: {refusal['code']}"


def test_a_run_ends_by_naming_the_file_to_open_first(tmp_path, capsys):
    run = _run(tmp_path)
    path = tmp_path / "given.json"
    path.write_text(json.dumps(GRID), encoding="utf-8")
    assert main(["run", str(run.output), "--output", str(tmp_path / "out"), "--settings", str(path)]) == 0
    captured = capsys.readouterr()
    assert captured.out == f"Done: {tmp_path / 'out'}\n" and (tmp_path / "out" / "images.csv").is_file()
    assert captured.err.splitlines()[-1] == f"Open first: {tmp_path / 'out' / 'images.csv'}"
