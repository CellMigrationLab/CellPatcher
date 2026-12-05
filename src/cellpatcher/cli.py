"""The ``cellpatcher`` command line: ``run``, ``check`` and ``settings`` (Spec ADR 0007, ADR 0011; layer: ui).

.. code-block:: text

    cellpatcher run   RUN_FOLDER --settings FILE [--output DIR] [--set SECTION.KEY=VALUE ...]
                      [--experiment-root DIR] [--masks-root DIR]
    cellpatcher check RUN_FOLDER (the same options): every check, nothing computed or written
    cellpatcher settings -o FILE --mode MODE [--run-folder RUN_FOLDER]

``--settings`` is an ADR 0011 settings file, or an earlier output folder (its recorded settings);
``--set`` changes one setting, its value in TOML (``--set grid.tile_size=64``). ``settings -o``
writes the settings of one mode with every default written out; with ``--run-folder`` (after the
folder's checks) each required setting without a default is a ``"<CHOOSE: ...>"`` placeholder
listing the allowed values, and the border setting ``cell.keep_border_objects`` is written with its
Spec default. An existing file is never replaced.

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
import tomllib
from collections.abc import Sequence
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    """Return the parser of ``run``, ``check`` and ``settings``."""
    parser = argparse.ArgumentParser(prog="cellpatcher", description="CellPatcher on a validated run folder.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "patch the run folder"), ("check", "check everything, compute nothing")):
        command = commands.add_parser(name, help=text)
        command.add_argument("run_folder")
        command.add_argument("--settings", required=True, help="settings file, or an earlier output folder")
        command.add_argument("--output", help="output folder (default: <run folder>__cellpatcher)")
        command.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
        command.add_argument("--experiment-root", help="where the experiment folder is now, if it moved")
        command.add_argument("--masks-root", help="where the masks folder is now, if it moved")
    settings = commands.add_parser("settings", help="write a settings file to fill")
    settings.add_argument("-o", "--output", required=True)
    settings.add_argument("--mode", required=True, choices=("cell", "grid", "random", "whole_fov"))
    settings.add_argument("--run-folder", help="list the allowed values of this run folder")
    return parser


def _changed(settings: object, changes: Sequence[str]) -> object:
    """Return the settings with each ``--set SECTION.KEY=VALUE`` applied (the value is TOML)."""
    if not changes:
        return settings
    from cellpatcher import _brick_settings

    data = dict(_brick_settings._read(settings)) if not isinstance(settings, dict) else dict(settings)
    for change in changes:
        key, _, text = change.partition("=")
        section, _, name = key.partition(".")
        if not text or not name:
            raise ValueError(f"--set {change!r} is not SECTION.KEY=VALUE")
        value = tomllib.loads(f"value = {text}")["value"]
        data[section] = {**data.get(section, {}), name: value}
    return data


def _write_settings(arguments: argparse.Namespace) -> None:
    """Write the settings file of ``settings -o`` (never replacing a file): what ``run`` takes.

    Preprocessing's ``settings_template`` of the mode's declaration, with or without a run folder:
    recorded facts are left out, so ``run`` accepts the file as written once its placeholders are filled.
    """
    from morphobricks_preprocessing import settings_template

    from cellpatcher.entry import declaration
    from cellpatcher.settings import default_settings

    path = Path(arguments.output)
    if path.exists():
        raise FileExistsError(f"{path} exists: give another file name; a settings file is never replaced.")
    inputs = None
    if arguments.run_folder is not None:
        from morphobricks_preprocessing.run_inputs import RunInputs

        inputs = RunInputs.open(arguments.run_folder)  # the folder's checks first: nothing written when refused
    export = default_settings(arguments.mode)["common"]["export"]
    given: dict[str, object] = {"common.export": {**export, "enabled": True}}  # the entry writes its output files
    # cell.patch_size is written as its default, "auto": the run's fitted crop extent (ADR 0012 FP3)
    text = settings_template(declaration(arguments.mode), inputs, given)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


EXIT_DONE, EXIT_REFUSED, EXIT_FAILED_IMAGES = 0, 1, 3


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return its exit status."""
    from morphobricks_preprocessing.entry_record import entry_error_json

    from cellpatcher.entry import run_folder

    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "settings":
            _write_settings(arguments)
            print(f"Wrote {arguments.output}")
            return 0
        settings = arguments.settings
        if arguments.set:
            settings = _changed(settings, arguments.set)
        result = run_folder(
            arguments.run_folder,
            arguments.output,
            settings=settings,
            experiment_root=arguments.experiment_root,
            masks_root=arguments.masks_root,
            check=arguments.command == "check",
        )
    except Exception as error:  # every refusal: one JSON object, exit 1
        print(entry_error_json(error), file=sys.stderr)
        return EXIT_REFUSED
    if arguments.command == "check":
        print(
            f"Check passed: {result.output}"
            + (" (an equal output exists: it would be reused)" if result.reused else "")
        )
    else:
        print(("Reused: " if result.reused else "Done: ") + str(result.output))
    failed = result.record.get("execution", {}).get("failed_images", ())
    return EXIT_FAILED_IMAGES if failed and not result.reused and arguments.command == "run" else EXIT_DONE


if __name__ == "__main__":
    raise SystemExit(main())
