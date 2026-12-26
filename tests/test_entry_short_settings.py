"""A settings file that leaves out what has a default (Spec ADR 0007 A16)."""

from cellpatcher import run_folder
from cellpatcher.cli import main
from cellpatcher.entry import SETTINGS_FILE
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
