"""MorphoBricks-Spec ADR 0014 S6/G10: the command line refuses as the Python route.

The outputs of every route (Python, the command line, the notebook) are compared bit for bit in
``tests/test_routes_demo_image.py``; here each declared refusal of the register is reached through
``run_folder`` and ``cellpatcher run`` with the same settings, and both must refuse with the same
code (the Spec's shared ``tools/gates/equivalence.py``).
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest

from cellpatcher import run_folder
from cellpatcher.cli import main
from tests.test_entry import _run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "gates"))
from equivalence import assert_same_refusal, cli_refusal  # noqa: E402  (the Spec's, vendored in tools/gates)

REFUSED = {  # the register's [[refusals]] rule = the --set changes that break it, on the grid defaults
    "unknown_mode": ['common.mode="tiles"'],
    "run_fact_as_setting": ['common.image_axes="YX"'],
    "missing_conditional_setting": ['common.t_policy="select"'],
}


@pytest.mark.parametrize("rule", REFUSED)
def test_the_command_line_refuses_as_the_python_route(tmp_path, capsys, rule):
    run = _run(tmp_path)
    settings = tmp_path / "settings.toml"
    assert main(["settings", "-o", str(settings), "--mode", "grid"]) == 0
    changes = [argument for change in REFUSED[rule] for argument in ("--set", change)]
    arguments = ["check", str(run.output), "--settings", str(settings), *changes]
    # The Python route's minimal dict (settings_version, the mode and the broken setting) and the CLI's
    # template (every default of the grid mode, written by ``cellpatcher settings --mode grid``) plus
    # ``--set`` are equivalent settings: a setting the dict leaves out takes the same default the template
    # writes, so both routes read the same values and must refuse with the same code.
    python = {}
    for change in REFUSED[rule]:
        key, value = change.split("=", 1)
        *sections, name = key.split(".")
        target = python
        for section in sections:
            target = target.setdefault(section, {})
        target[name] = tomllib.loads(f"value = {value}")["value"]
    python.setdefault("settings_version", 1)
    python.setdefault("common", {}).setdefault("mode", "grid")
    capsys.readouterr()
    assert_same_refusal(
        {
            "run_folder": lambda: run_folder(run.output, tmp_path / "python", check=True, settings=python),
            "cli": lambda: cli_refusal(main, arguments),
        },
        code="ENTRY_SETTING_INVALID",
    )
