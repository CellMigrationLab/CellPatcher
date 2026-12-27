"""A settings file that leaves out what has a default (Spec ADR 0007 A16)."""

from cellpatcher import run_folder
from cellpatcher.cli import main
from cellpatcher.entry import SETTINGS_FILE
from cellpatcher.settings import default_settings, load_settings
from tests.test_entry import _run, certain

__all__ = ["certain"]  # the fixture


def test_a_short_file_is_the_full_file_and_check_lists_its_defaults(tmp_path, certain, capsys):
    """Spec ADR 0007 A16: a setting that has a default may be left out, and is said."""
    run = _run(tmp_path)
    short, full = tmp_path / "short.toml", tmp_path / "full.toml"
    short.write_text('settings_version = 1\n[entry]\nmask_id = "Cells"\n', encoding="utf-8")
    assert main(["settings", "-o", str(full)]) == 0
    off = "# mask_id =   (off: uncomment and set a value to use it)"
    full.write_text(full.read_text(encoding="utf-8").replace(off, 'mask_id = "Cells"'), encoding="utf-8")
    capsys.readouterr()
    assert main(["check", str(run.output), "--settings", str(short)]) == 0
    listed = capsys.readouterr().out
    assert 'mode = "cell"' in listed and 'patch_size = "auto"' in listed and "mask_id" not in listed
    assert main(["check", str(run.output), "--settings", str(full)]) == 0
    assert "left out" not in capsys.readouterr().out
    first = run_folder(run.output, settings=short)
    assert run_folder(run.output, settings=full).reused
    text = (first.output / SETTINGS_FILE).read_text(encoding="utf-8")
    assert 'patch_size = "auto"  # default' in text and 'mask_id = "Cells"\n' in text
    assert run_folder(run.output, settings=first.output / SETTINGS_FILE).reused


def test_a_sub_table_given_in_part_is_recorded_as_given(tmp_path):
    run = _run(tmp_path)
    part = {"enabled": True}
    settings = {"common": {"mode": "grid", "normalization": part}, "grid": {"tile_size": 8}}
    result = run_folder(run.output, tmp_path / "out", settings=settings)
    assert dict(result.record["settings"]["common.normalization"]["value"]) == part  # nothing filled in
    used = load_settings(result.output / SETTINGS_FILE)["common"]["normalization"]
    assert used == {**default_settings()["common"]["normalization"], **part}  # the run's values: the defaults
