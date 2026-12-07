"""The code standards (spec §9): this brick's baseline, layers and Ruff guards.

The shared rules themselves are tested in MorphoBricks-Spec (tools/test_gates_shared.py).

``tests/guard_fixtures`` holds deliberately bad modules; Ruff skips them in normal runs
(``extend-exclude``) and these tests lint them explicitly to prove each rule fires.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARDS = Path(__file__).parent / "guard_fixtures"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "gates"))

import check  # noqa: E402
from code_rules import baseline_key  # noqa: E402


def test_the_repository_matches_its_baseline():
    """No new violation, none grown, and the baseline as small as the code allows."""
    assert check.baseline_problems() == []


def test_every_package_module_has_a_layer():
    layers = check.config()["layers"]
    package = ROOT / check.config()["package"]
    modules = {check._module_name(path, package) for path in package.rglob("*.py")}
    assert modules == set(layers)


def ruff_codes(path: Path) -> set[str]:
    result = subprocess.run(
        [
            sys.executable,
            *("-m", "ruff", "check", "--no-cache", "--output-format=concise"),
            # The fixtures live under tests/, whose ignores would hide the rules.
            *("--config", "lint.per-file-ignores = {}", str(path)),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in result.stdout.splitlines() if ": " in line]
    return {line.split(": ", 1)[1].split(" ", 1)[0] for line in lines}


@pytest.mark.parametrize(
    ("fixture", "code"),
    [
        ("missing_annotation.py", "ANN001"),
        ("too_complex.py", "C901"),
        ("many_arguments.py", "PLR0913"),
        # A blanket noqa would hide every rule from the noqa ratchet.
        ("blanket_noqa.py", "PGH004"),
        ("missing_annotation.py", "I002"),
    ],
)
def test_ruff_guard_catches(fixture, code):
    assert code in ruff_codes(GUARDS / fixture)


NOQA = "# " + "noqa"
"""Built, not written out, so this file's test data is not counted by the noqa ratchet."""


def test_ruff_findings_are_counted_per_function_and_rule(tmp_path, monkeypatch):
    """CellPatcher's Ruff debt is baselined per file, function and rule name (tools/check.py)."""
    monkeypatch.setattr(check, "ROOT", tmp_path)
    source = "def outer(a):\n    def inner(b):\n        return b\n    return a\n"
    (tmp_path / "m.py").write_text(source, encoding="utf-8")

    def finding(row, name):
        return {"filename": str(tmp_path / "m.py"), "location": {"row": row}, "name": name}

    findings = [
        finding(1, "missing-type-function-argument"),
        finding(2, "missing-type-function-argument"),
        finding(2, "missing-return-type-private-function"),
        finding(4, "missing-type-function-argument"),
    ]
    assert check.ruff_problems(findings) == [
        "m.py inner: 1 Ruff findings missing-return-type-private-function",
        "m.py inner: 1 Ruff findings missing-type-function-argument",
        "m.py outer: 2 Ruff findings missing-type-function-argument",
    ]
    # The count is the size; the rule's name (no digits) keeps rules apart in the key.
    assert baseline_key("m.py outer: 2 Ruff findings missing-type-function-argument") == (
        "m.py outer: # Ruff findings missing-type-function-argument",
        2,
    )
    module_level = [{**finding(1, "unsorted-imports"), "location": {"row": 5}}]
    (tmp_path / "m.py").write_text(source + "import os\n", encoding="utf-8")
    assert check.ruff_problems(module_level) == ["m.py <module>: 1 Ruff findings unsorted-imports"]


def test_a_noqa_comment_silences_no_ruff_finding(tmp_path, monkeypatch):
    """A new ``# noqa`` for a rule outside the shared ratchet still counts against the baseline."""
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "LINTED", ("pkg",))
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text(f"import os  {NOQA}: F401\n", encoding="utf-8")
    assert "pkg/m.py <module>: 1 Ruff findings unused-import" in check.ruff_problems(check.ruff_findings())


@pytest.mark.parametrize("option", ["--update-baseline", "--write-baseline", "--lower-baseline", "--rename"])
def test_baseline_options_are_refused_off_python_3_11_with_a_message(option):
    message = check.baseline_refusal([option, "OLD=NEW"], version=(3, 13))
    assert message is not None and message.startswith(f"REFUSED {option}")
    assert "3.11" in message and "3.13" in message and "Nothing was changed" in message
    assert check.baseline_refusal([option, "OLD=NEW"], version=(3, 12)) is not None
    assert check.baseline_refusal([], version=(3, 13)) is None  # a plain check is not refused


def test_baseline_options_on_python_3_11():
    assert check.baseline_refusal(["--update-baseline"], version=(3, 11)) is None
    assert check.baseline_refusal(["--rename", "A=B"], version=(3, 11)) is None
    # the gates' own options are never forwarded by this script, on any Python
    assert "gates.py" in check.baseline_refusal(["--lower-baseline"], version=(3, 11))
    assert "gates.py" in check.baseline_refusal(["--write-baseline", "--reason", "x"], version=(3, 11))


@pytest.mark.parametrize(
    "argv", [["--update-baseline"], ["--rename", "a=b"], ["--write-baseline"], ["--lower-baseline"]]
)
def test_main_refuses_a_baseline_option_before_changing_anything(argv, monkeypatch, tmp_path, capsys):
    """Off 3.11 (made so by the gate interpreter changed here), nothing is read, run or written."""
    monkeypatch.setattr(check, "GATES_PYTHON", (0, 0))
    monkeypatch.setattr(check, "ROOT", tmp_path)
    baseline = tmp_path / "baseline.json"
    baseline.write_text('{"problems": {"a": 1}}\n', encoding="utf-8")

    def forbidden(*_arguments, **_keywords):
        raise AssertionError("ran after the refusal")

    for name in ("update_baseline", "rename_baseline", "baseline_problems", "all_problems"):
        monkeypatch.setattr(check, name, forbidden)
    monkeypatch.setattr(check.subprocess, "run", forbidden)
    monkeypatch.setattr(check.gates, "run", forbidden)
    assert check.main(argv) == 2
    assert capsys.readouterr().err.startswith("REFUSED")
    assert baseline.read_text(encoding="utf-8") == '{"problems": {"a": 1}}\n'
    assert [path.name for path in tmp_path.iterdir()] == ["baseline.json"]
