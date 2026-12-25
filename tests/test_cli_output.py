"""The command line prints any folder name, also into a file that cannot hold it."""

import io
import sys

from cellpatcher.cli import main


def test_a_name_the_output_cannot_hold_is_no_error(tmp_path, monkeypatch):
    # Windows, output sent to a file: the code page has no Japanese characters.
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written, encoding="cp1252"))
    target = tmp_path / "\u5b9f\u9a13.toml"
    assert main(["settings", "-o", str(target)]) == 0
    sys.stdout.flush()
    assert target.is_file()
    assert written.getvalue().startswith(b"Wrote ")
