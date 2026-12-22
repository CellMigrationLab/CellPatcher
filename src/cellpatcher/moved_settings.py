"""The settings that stood in ``[cell]`` until CellPatcher 0.11 and where each stands now (Spec ADR 0013).

The border choice ``keep_border_objects`` is shared by the entries of several bricks: it is in ``[common]``. The
choice of the cell mode's objects (``object_set``, ``mask_id``, ``binary_mask_policy``) says how a run on a folder
picks them: it is in ``[entry]``. The names of the keys did not change, and the other keys of ``[cell]`` stay.

A settings file, a mapping or a ``--set`` that still names one of them in ``[cell]`` is refused, never read in part or
ignored: one refusal names every old key with the line to move and its new section (:func:`moved_problems`). The
record of an earlier output is different: nobody can correct it, and it must describe the same run as before, so its
keys are read under their new names (:func:`renamed`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from morphobricks_preprocessing.entry_errors import InvalidSetting

OLD = "cell"
"""The section of these keys in CellPatcher 0.11 and earlier."""
ENTRY = "entry"
"""The section of the settings that say how to run on a folder (ADR 0013)."""
SHARED = ("keep_border_objects",)
"""The moved keys that stand in ``[common]``."""
OWN = ("mask_id", "object_set", "binary_mask_policy")
"""The moved keys that stand in ``[entry]``."""
MOVED: Mapping[str, str] = {
    f"{OLD}.{key}": f"{'common' if key in SHARED else ENTRY}.{key}" for key in (*SHARED, *OWN)
}
"""Each old ``cell.<key>`` and its new place."""
TEMPLATE_HINT = "`cellpatcher settings -o FILE` writes a new file to fill."


def _toml(value: object) -> str:
    """Return ``value`` as TOML writes it on one line."""
    return json.dumps(value, ensure_ascii=False, default=str)


def _problem(key: str, value: object, command_line: bool) -> InvalidSetting:
    """Return the refusal of one old key: its new place, as a line of the file or as a ``--set``."""
    old, new = f"{OLD}.{key}", MOVED[f"{OLD}.{key}"]
    section = new.split(".", 1)[0]
    fix = f"Write --set '{new}={_toml(value)}'" if command_line else (
        f"Move the line `{key} = {_toml(value)}` from [{OLD}] to [{section}]")
    return InvalidSetting(old, f"{key} is now in [{section}] ({new})", f"{fix}.")


def moved_problems(
    settings: Mapping[str, Any], *, replay: str = "", command_line: bool = False
) -> list[InvalidSetting]:
    """Return the refusal of every moved key ``settings`` still holds in ``[cell]``: one problem for each key.

    ``replay`` is an output folder whose ``settings_used.toml`` this is: the folder itself can still be given.
    ``command_line`` says the keys came from ``--set``.
    """
    part = settings.get(OLD)
    if not isinstance(part, Mapping):
        return []
    problems = [_problem(str(key), value, command_line) for key, value in part.items() if f"{OLD}.{key}" in MOVED]
    if not problems or command_line:
        return problems
    last = problems[-1]
    again = f" To repeat the run of {replay}, give that folder as the settings instead of this file." if replay else ""
    return [*problems[:-1], InvalidSetting(last.key, last.reason, f"{last.fix} {TEMPLATE_HINT}{again}")]


def message(problems: list[InvalidSetting]) -> str:
    """Return the problems as the text of one refusal, a line for each key."""
    return "\n".join(f"{problem.key}: {problem.reason}. {problem.fix}" for problem in problems)


BORDER = "common.keep_border_objects"
"""The border setting: recorded by every run since its move, by cell-mode runs only before it."""


def renamed(recorded: Mapping[str, object]) -> dict[str, object]:
    """Return recorded settings (``<section>.<key>`` -> value) under today's names.

    A grid, random or whole_fov output of 0.11 recorded no border setting: it had no effect there, so it is
    read as its default, false.
    """
    found = {MOVED.get(key, key): value for key, value in recorded.items()}
    found.setdefault(BORDER, False)
    return found
