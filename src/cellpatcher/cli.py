"""The ``cellpatcher`` command line: ``run``, ``check`` and ``settings`` (layer: ui).

.. code-block:: text

    cellpatcher settings -o FILE [--mode MODE]
    cellpatcher run   RUN_FOLDER [--settings FILE] [--set KEY=VALUE ...] [--output DIR]
                      [--experiment-root DIR] [--masks-root DIR]
    cellpatcher check RUN_FOLDER (the same options): every check, nothing computed or written

A wrapper of the Python steps (:mod:`cellpatcher.settings`, :func:`cellpatcher.run_folder`): ``settings
-o`` writes every setting with its default and help (``settings_text(default_settings(mode))``, an off
setting as a comment; not ``save_settings``, which leaves off settings out);
``run`` loads ``--settings`` (default: every default), applies each ``--set`` (``update_settings``)
and patches the run folder. ``--set`` names a setting by its path, the value one TOML value
(text in quotes): ``--set 'common.mode="grid"'``, ``--set grid.tile_size=64``,
``--set 'common.normalization.scope="fov"'``.
``--settings`` may also be an earlier output folder (its recorded settings, without ``--set``). An
existing settings file is never replaced.

Exit status (Spec ADR 0007, as fiberfeatures' and MorphoRelate's): ``0`` done, reused or checked; ``1``
refused, with one JSON object on stderr (``code``, ``message``, ``fix``, ``subjects``) and nothing written;
``3`` the output is written and some image failed, named by the record's ``execution.failed_images``. A
reused output is ``0``, whatever it holds. CellPatcher's route stops at the first image that fails (a failing
image aborts the run), so that run is a refusal (``1``, its output removed) and a written output's
``failed_images`` is ``[]``: ``3`` is never reached today.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    """Return the parser of ``run``, ``check`` and ``settings``."""
    parser = argparse.ArgumentParser(prog="cellpatcher", description="CellPatcher on a validated run folder.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "patch the run folder"), ("check", "check everything, compute nothing")):
        command = commands.add_parser(name, help=text)
        command.add_argument("run_folder")
        command.add_argument("--settings", help="settings file (default: every default), or an earlier output folder")
        command.add_argument("--output", help="output folder (default: <run folder>__cellpatcher)")
        command.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        command.add_argument("--experiment-root", help="where the experiment folder is now, if it moved")
        command.add_argument("--masks-root", help="where the masks folder is now, if it moved")
    settings = commands.add_parser("settings", help="write every setting with its default, to change")
    settings.add_argument("-o", "--output", required=True)
    settings.add_argument("--mode", choices=("cell", "grid", "random", "whole_fov"), help="patch mode (default: cell)")
    return parser


def changes_of(changes: Sequence[str]) -> dict:
    """Return ``--set KEY=VALUE`` arguments as a change of :func:`~cellpatcher.settings.update_settings`.

    ``KEY`` is a dotted path (``common.mode``, ``grid.tile_size``, ``common.normalization.scope``); the value
    is one TOML value (``64``, ``true``, ``[1.0, 99.8]``, ``"fov"``): text needs its quotes. This is the
    shared parser (``_brick_settings.parse_set``, Spec ADR 0011), which names every bad item in one ``SetError``.
    """
    from cellpatcher.settings import parse_set

    return parse_set(changes)


def _settings_of(arguments: argparse.Namespace) -> object:
    """Return what ``run`` and ``check`` patch with: what the settings file sets, then each ``--set``.

    A settings file or ``--set`` change that is not a setting is the Python route's refusal,
    ``ENTRY_SETTING_INVALID`` (Spec ADR 0014 G10), not an error without a code.
    """
    from morphobricks_preprocessing.entry_errors import InvalidSetting, entry_setting_invalid

    from cellpatcher.entry import given_settings
    from cellpatcher.settings import COMMON, MODE, MODE_SECTIONS, SetError, read_settings, update_settings

    given = arguments.settings
    if given is not None and Path(given).is_dir():
        if arguments.set:
            raise entry_setting_invalid([InvalidSetting(
                "--set", "--set changes a settings file, not an earlier output folder's settings",
                "Write a settings file (cellpatcher settings -o FILE), give it with --settings, then --set.",
            )])
        return given
    loaded = given_settings(given)
    try:
        changes = changes_of(arguments.set)
    except SetError as exc:
        fix = "One TOML line each, KEY=VALUE: quote text, --set 'common.mode=\"grid\"'."
        parts = [problem.partition(": ") for problem in exc.problems]
        problems = [InvalidSetting(item, reason or item, fix) for item, _, reason in parts]
        raise entry_setting_invalid(problems) from exc
    except ValueError as exc:
        raise entry_setting_invalid([InvalidSetting("settings", str(exc), "Correct the settings.")]) from exc
    try:
        update_settings(loaded, changes)  # every name and value checked
    except (ValueError, TypeError) as exc:
        raise entry_setting_invalid([InvalidSetting("settings", str(exc), "Correct the settings.")]) from exc
    named = read_settings(given)  # only what is set, so that the run records the rest as defaults
    merged = _merged(named, changes)
    mode = merged[COMMON].get(MODE, loaded[COMMON][MODE])
    # Without the sections this run does not use, so that a changed one never picks the mode.
    return {key: value for key, value in merged.items() if key not in MODE_SECTIONS or key == mode}


def _merged(settings: dict, changes: Mapping) -> dict:
    """Return ``settings`` with ``changes`` on top, tables merged key by key."""
    for key, value in changes.items():
        table = settings.get(key)
        settings[key] = _merged(dict(table), value) if isinstance(table, dict) and isinstance(value, dict) else value
    return settings


def _write_settings(arguments: argparse.Namespace) -> None:
    """Write every setting with its default and help (``settings -o``), never replacing a file."""
    from cellpatcher.settings import default_settings, settings_text

    path = Path(arguments.output)
    if path.exists():
        raise FileExistsError(f"{path} exists: give another file name; a settings file is never replaced.")
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(settings_text(default_settings(arguments.mode)))


EXIT_DONE, EXIT_REFUSED, EXIT_FAILED_IMAGES = 0, 1, 3


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return its exit status."""
    from morphobricks_preprocessing import entry_error_json, refusal_text

    from cellpatcher.entry import run_folder

    # Windows writes to a file or pipe in a code page without every folder name: such a
    # character is printed as "?", as preprocessing does. stderr never fails on it.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "settings":
            _write_settings(arguments)
            print(f"Wrote {arguments.output}")
            return 0
        result = run_folder(
            arguments.run_folder,
            arguments.output,
            settings=_settings_of(arguments),
            experiment_root=arguments.experiment_root,
            masks_root=arguments.masks_root,
            check=arguments.command == "check",
        )
    except Exception as error:  # every refusal: text for a person, then one JSON object; exit 1
        refusal = entry_error_json(error)
        print(refusal_text(refusal), file=sys.stderr)
        print(refusal, file=sys.stderr)  # the last line, for a program (Spec ADR 0007)
        return EXIT_REFUSED
    if arguments.command == "check":
        print(
            f"Check passed: {result.output}"
            + (" (an equal output exists: it would be reused)" if result.reused else "")
        )
        if defaults := result.defaults_text():
            print(defaults)
    else:
        print(("Reused: " if result.reused else "Done: ") + str(result.output), flush=True)
        print(f"Open first: {result.output / 'images.csv'}", file=sys.stderr)
    failed = result.record.get("execution", {}).get("failed_images", ())
    return EXIT_FAILED_IMAGES if failed and not result.reused and arguments.command == "run" else EXIT_DONE


if __name__ == "__main__":
    raise SystemExit(main())
