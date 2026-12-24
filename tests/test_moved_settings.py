"""Settings files of CellPatcher 0.11 and earlier through the entry (Spec ADR 0013, amendment of 16 December 2026).

``cell.keep_border_objects`` moved to ``[common]``; ``cell.mask_id``, ``cell.object_set`` and
``cell.binary_mask_policy`` to ``[entry]``. A file, mapping or ``--set`` that still holds them is refused
with one line per key; an earlier output's record is read under the new names.
"""

import json
import os

import pytest
from morphobricks_preprocessing import EntryError

from cellpatcher import run_folder
from cellpatcher.cli import main
from cellpatcher.entry import SETTINGS_FILE
from tests.test_entry import GRID, _cell, _run


def test_a_settings_file_of_cellpatcher_0_11_is_refused_one_line_per_moved_key(tmp_path):
    # Spec ADR 0013, amendment of 16 December 2026: the border to [common], the choice of objects to [entry].
    run = _run(tmp_path)
    old = tmp_path / "old.toml"
    old.write_text('settings_version = 1\n[cell]\nkeep_border_objects = true\nmask_id = "Cells"\n', encoding="utf-8")
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=old, check=True)
    lines = [line for line in str(error.value).splitlines() if "ENTRY_SETTING_INVALID: cell." in line]
    assert error.value.code == "ENTRY_SETTING_INVALID" and len(lines) == 2, str(error.value)
    assert "Write `keep_border_objects = true` in [common]" in lines[0]
    assert 'Write `mask_id = "Cells"` in [entry]' in lines[1]
    assert "cellpatcher settings -o FILE" in lines[1]


def test_set_of_a_moved_key_is_refused_naming_the_set_to_write(tmp_path, capsys):
    run = _run(tmp_path)
    arguments = ["check", str(run.output), "--set", "cell.keep_border_objects=true", "--set", 'cell.mask_id="Cells"']
    assert main(arguments) != 0
    refusal = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert refusal["subjects"] == ["cell.keep_border_objects", "cell.mask_id"]
    assert "Write --set common.keep_border_objects=true" in refusal["fix"]
    quoted = "\"entry.mask_id='Cells'\"" if os.name == "nt" else "'entry.mask_id=\"Cells\"'"  # for this system's shell
    assert f"Write --set {quoted} instead." in refusal["fix"]


def test_an_earlier_outputs_settings_file_of_0_11_says_to_give_the_folder(tmp_path):
    run = _run(tmp_path)
    first = run_folder(run.output, tmp_path / "first", settings=_cell()).output
    (first / SETTINGS_FILE).write_text('settings_version = 1\n[cell]\nmask_id = "Cells"\n', encoding="utf-8")
    with pytest.raises(EntryError) as error:
        run_folder(run.output, settings=first / SETTINGS_FILE, check=True)
    assert f"To repeat the run of {first}, give that folder as the settings instead of this file." in str(error.value)


def test_the_record_of_an_output_of_0_11_is_read_under_the_new_names(tmp_path):
    from morphobricks_preprocessing.entry_record import identity_digest

    run = _run(tmp_path)
    first = run_folder(run.output, tmp_path / "first", settings=_cell(keep_border_objects=True)).output
    record_path = first / "morphobricks_entry.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for old, new in (("cell.keep_border_objects", "common.keep_border_objects"), ("cell.mask_id", "entry.mask_id")):
        record["settings"][old] = record["settings"].pop(new)
    record["identity"] = identity_digest(record)  # as CellPatcher 0.11 wrote it
    record_path.write_text(json.dumps(record), encoding="utf-8")
    again = run_folder(run.output, tmp_path / "again", settings=first, check=True)
    settings = again.record["settings"]
    assert settings["common.keep_border_objects"]["value"] is True and settings["entry.mask_id"]["value"] == "Cells"
    assert not {"cell.keep_border_objects", "cell.mask_id"} & set(settings)


def test_the_record_of_a_0_11_grid_output_without_a_border_setting_is_replayed(tmp_path):
    # CellPatcher 0.11 recorded cell.keep_border_objects in cell mode only: a grid record has none.
    from morphobricks_preprocessing.entry_record import identity_digest

    run = _run(tmp_path)
    first = run_folder(run.output, tmp_path / "first", settings=GRID).output
    record_path = first / "morphobricks_entry.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    del record["settings"]["common.keep_border_objects"]
    record["identity"] = identity_digest(record)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    again = run_folder(run.output, tmp_path / "again", settings=first, check=True)
    assert again.record["settings"]["common.keep_border_objects"]["value"] is False


@pytest.mark.parametrize("mode", ["grid", "cell"])
def test_entry_settings_are_recorded_in_cell_mode_only(tmp_path, mode):
    run = _run(tmp_path)
    settings = GRID if mode == "grid" else _cell()
    settings = {**settings, "entry": {**settings.get("entry", {}), "object_set": "cells"}}
    recorded = set(run_folder(run.output, settings=settings, check=True).record["settings"])
    assert ({key for key in recorded if key.startswith("entry.")} == set()) is (mode == "grid")
