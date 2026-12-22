"""CellPatcher's entry on a validated run folder (Spec ADR 0007, revision R2; layer: orchestration).

``cellpatcher.run_folder(run_folder, output=None, *, settings=..., check=False)`` patches a
preprocessing run folder with the settings a person passed, and nothing else: the run folder is the
only path (RE2), every refusal of ``RunInputs.open`` (``RUN_FOLDER_*``, ``A_DESCRIPTION_REQUIRED``,
``A_DRAFT_REFUSED``) and of the resolver is passed on unchanged, and the output is
``<parent>/<run folder name>__cellpatcher`` (RE9) with its record ``morphobricks_entry.json``
written last (RE8). The pieces are preprocessing's, the one implementation of every brick's entry
(ADR 0007 J2-0): the declaration reader, the settings resolution, the record, the code identity and
the reuse-or-refuse rule.

- **The settings** are the one file every route runs (:mod:`cellpatcher.settings`): a settings file
  or mapping is loaded onto the defaults (``load_settings``: what it leaves out is the default, and
  what is not a setting is refused naming why), and its ``common.mode`` picks the section the run uses. The
  **declaration** is ``defaults.toml`` plus ``entry_settings.json`` (type, allowed values, when
  required), for ``common``, that mode's section and, in cell mode, ``entry`` (the choice of objects,
  Spec ADR 0013): those settings are resolved, recorded and in the output's identity.
  ``common.keep_border_objects`` (``false``; ADR 0012 FP9) is the border setting. A file that still
  holds a moved key in ``[cell]`` is refused with one line per key (:mod:`cellpatcher.moved_settings`);
  an earlier output's record is read under the new names.
- **``cell.patch_size = "auto"``** (owner decision B1 Q8 of 2 December 2026) is the run's crop
  extent, Spec ADR 0012 FP3: :func:`~cellpatcher.object_extent.fit_max_object_extent` of the cell
  mode's object set over every FOV of the run folder, over the objects the run keeps (its border
  and area settings), fitted after the resolver's answers and
  before the reuse check, so every object gets that one side. The record keeps the setting
  ``"auto"`` and, next to it, ``cell.patch_size_fitted`` (source ``fitted``, in the identity: a
  changed fit is another output) with the fit's record; ``run_config.json`` cuts at the fitted side
  (``cell.patch_size``) and records ``patch_size_fit`` (the setting ``"auto"`` and the fit). An
  integer is cut as given. (Outside the entry, ``CellConfig(patch_size="auto")`` sizes each patch
  to its own object.)
- **Every setting recorded**: since the settings are loaded onto the defaults, the record lists
  every setting of the run with its value, ``equals_default`` saying which were left at their
  default (owner decision of 5 December 2026: one settings file for every route). A setting
  required only with another (``common.t_index`` with ``t_policy = "select"``) is refused when
  left out.
- **Same outputs** (E3): the run is the brick's one file run, :func:`cellpatcher.orchestration.patch_run`,
  on the run's experiment and masks folders, into the output folder.
- **Publication.** The output folder is created exclusively (it fails when it exists) and the run
  writes into it directly, the record last: ``run_config.json`` records the folder it was written
  to, so a staging folder renamed afterwards would record another path than the output's. A run
  that fails removes the folder it created; a folder without a record is never reused
  (``ENTRY_OUTPUT_INCOMPLETE``).
- **Failed images** (ADR 0007 exit status 3): the record's ``execution.failed_images`` (the key
  fiberfeatures and MorphoRelate record) is ``[]``. CellPatcher's route stops at the first image
  that fails (a failing image aborts ``patch_run``), so such a run is
  refused and its output removed, never written with failed images.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
from collections.abc import Callable, Mapping
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from morphobricks_preprocessing import EntryDeclaration, EntryResult, EntrySettings
    from morphobricks_preprocessing.run_inputs import RunInputs

BRICK_ID = "cellpatcher"
DISTRIBUTION = "cellpatcher"
DECLARATION_FILE = "entry_settings.json"
SETTINGS_FILE = "settings_used.toml"
"""The effective settings, written in the output and listed in its record (ADR 0007 R2)."""
MODES = ("cell", "grid", "random", "whole_fov")
ENTRY = "entry"
"""The section of the cell mode's choice of objects (Spec ADR 0013)."""
AUTO = "auto"
"""``cell.patch_size``'s one text value in the entry: the run's fitted crop extent (ADR 0012 FP3)."""
PATCH_SIZE, FITTED_KEY = "cell.patch_size", "cell.patch_size_fitted"
FIT_KEY = "patch_size_fit"
"""The top-level ``run_config.json`` key of an ``"auto"`` patch size's fit."""


def declaration(mode: str | None = None) -> EntryDeclaration:
    """Return CellPatcher's entry declaration: every section, or the sections a run of ``mode`` uses.

    Those of :func:`run_section_names`.

    ``defaults.toml`` (default, unit, help) with ``entry_settings.json`` (type, allowed values,
    when required).

    Raises
    ------
    ValueError
        For a mode other than ``cell``, ``grid``, ``random`` or ``whole_fov``.
    """
    import json

    from morphobricks_preprocessing import read_declaration

    from cellpatcher.settings import _defaults

    if mode is not None and mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {list(MODES)}")
    sections = ("common", ENTRY, *MODES) if mode is None else run_section_names(mode)
    defaults = {section: entries for section, entries in _defaults().items() if section in sections}
    data = json.loads((resources.files(__package__) / DECLARATION_FILE).read_bytes())
    declared = {key: item for key, item in data.items() if key.split(".", 1)[0] in sections}
    return read_declaration(BRICK_ID, _as_defaults_file(defaults), declared)


def _as_defaults_file(table: Mapping) -> dict:
    """Return parsed ``defaults.toml`` entries as the mapping ``read_defaults`` reads."""
    found: dict = {"settings_version": 1}
    for section, entries in table.items():
        for name, entry in entries.items():
            item = {"unit": entry.unit, "help": entry.help}
            if entry.has_default:
                item["default"] = entry.default
            found.setdefault(section, {})[name] = item
    return found


def given_settings(settings: str | os.PathLike | Mapping | None) -> dict:
    """Return the settings a run uses: a settings file or mapping on the defaults (None: the defaults).

    Raises
    ------
    EntryError
        ``ENTRY_SETTING_INVALID`` when the file cannot be read or holds what is not a setting.
    """
    from morphobricks_preprocessing.entry_errors import InvalidSetting, entry_setting_invalid

    from cellpatcher.settings import MovedSettingsError, load_settings

    try:
        return load_settings(settings)
    except MovedSettingsError as exc:
        raise entry_setting_invalid(_with_replay(exc.problems, settings)) from exc
    except (ValueError, TypeError, OSError) as exc:
        raise entry_setting_invalid([InvalidSetting("settings", str(exc), "Correct the settings.")]) from exc


def run_section_names(mode: str) -> tuple[str, ...]:
    """Return the sections a run of ``mode`` uses: ``common``, ``entry`` in cell mode, and the mode's section."""
    return ("common", *((ENTRY,) if mode == "cell" else ()), mode)


def refuse_moved_changes(changes: Mapping) -> None:
    """Refuse ``--set`` changes that name a moved key of ``[cell]``: one problem per key, each the ``--set`` to write.

    Raises
    ------
    EntryError
        ``ENTRY_SETTING_INVALID`` (:mod:`cellpatcher.moved_settings`).
    """
    from morphobricks_preprocessing.entry_errors import entry_setting_invalid

    from cellpatcher.moved_settings import moved_problems

    problems = moved_problems(changes, command_line=True)
    if problems:
        raise entry_setting_invalid(problems)


def _with_replay(problems: list, settings: object) -> list:
    """Return the moved keys' problems, saying so when the file is an earlier output's ``settings_used.toml``."""
    from morphobricks_preprocessing import ENTRY_FILENAME
    from morphobricks_preprocessing.entry_errors import InvalidSetting

    if isinstance(settings, Mapping) or not (Path(settings).parent / ENTRY_FILENAME).is_file():
        return problems
    last = problems[-1]
    again = f" To repeat the run of {Path(settings).parent}, give that folder as the settings instead of this file."
    return [*problems[:-1], InvalidSetting(last.key, last.reason, last.fix + again)]


def _run_sections(settings: Mapping) -> dict:
    """Return the sections a run of ``settings`` uses (:func:`run_section_names`)."""
    names = run_section_names(settings["common"]["mode"])
    return {"settings_version": 1, **{name: settings.get(name, {}) for name in names}}


def with_patch_size(declared: EntryDeclaration, given: Mapping | None) -> EntryDeclaration:
    """Return the declaration that checks the ``cell.patch_size`` given: an integer, or ``"auto"``.

    A declaration has one type per setting (preprocessing's ``TYPES``): ``entry_settings.json``
    declares the integer, and a text value given is checked against the one text value, ``"auto"``,
    so ``"auto"`` is accepted and any other text is refused naming it (``ENTRY_SETTING_INVALID``).
    """
    from morphobricks_preprocessing.entry_settings import PLACEHOLDER

    cell = (given or {}).get("cell")
    value = cell.get("patch_size") if isinstance(cell, Mapping) else None
    if PATCH_SIZE not in declared.settings or not isinstance(value, str) or value.startswith(PLACEHOLDER):
        return declared
    settings = dict(declared.settings)
    settings[PATCH_SIZE] = dataclasses.replace(settings[PATCH_SIZE], type="string", allowed=(AUTO,))
    return dataclasses.replace(declared, settings=settings)


def entry_config(entry: EntrySettings, mode: str, inputs: RunInputs, output: Path) -> object:
    """Return the :class:`~cellpatcher.CellPatcherConfig` of an entry run (its settings, then the folder's facts).

    The normalization inputs are the run's: the file run reads its ``plane_histograms.parquet``, and
    the experiment and masks folders are the ones the run is opened with.
    """
    from cellpatcher.settings import config_from_settings

    config = config_from_settings({"settings_version": 1, **entry.as_settings()}, mode)
    config.common.preprocessing_run, config.common.output_dir = str(inputs.output_folder), str(output)
    config.export.enabled = True
    return config


def _request_parts(inputs: RunInputs, config: object) -> tuple[dict, dict, str | None]:
    """Return the record's ``resolver`` and ``source`` parts and the cell mode's object set (else None).

    The parts are the request the run asks, as resolved.
    """
    from morphobricks_preprocessing.entry_record import resolver_part, source_part

    from cellpatcher.file_runs import masks_used
    from cellpatcher.run_request import ask, build_request, raise_refusals, request_for

    # The request open_file_run resolves for this config (its channel IDs, object set and region).
    asked = request_for(config, inputs, masks_used(config, inputs.masks_root))
    resolved = ask(inputs, build_request(asked.ids, asked.mask_id, config.cell.binary_mask_policy, asked.region_id))
    raise_refusals(resolved, asked.ids, asked.region_id)  # as the file run passes them on
    images = [fov.relative_path for fov in inputs.fovs()]
    masks = [mask.mask_id for selection in resolved.selections for mask in selection.masks]
    return resolver_part(resolved.provenance), source_part(inputs, images, masks), asked.mask_id


def fitted_patch_size(inputs: RunInputs, config: object, object_set: str) -> dict[str, object]:
    """Fit an ``"auto"`` patch size: the run's crop extent of ``object_set`` (Spec ADR 0012 FP3).

    Every FOV of the run folder, the mask asked in the role ``objects`` with the cell mode's
    ``binary_mask_policy``, over the objects the run keeps (owner decision B1 Q14 of 2 December
    2026): those touching the border only with ``common.keep_border_objects = true``, and only those
    within ``cell.min_area`` and ``cell.max_area``. Returns the
    fit's record with the object set: ``object_set``, ``extent``, ``plane``, ``label_id``,
    ``n_objects``, ``n_planes``.

    Raises
    ------
    FitError
        ``FIT_NO_OBJECT`` when no plane holds an object the run keeps.
    """
    from cellpatcher.object_extent import fit_max_object_extent

    cell = config.cell
    fit = fit_max_object_extent(
        inputs,
        [object_set],
        binary_mask_policy=cell.binary_mask_policy,
        keep_border_objects=not cell.exclude_border,
        min_area=cell.min_area,
        max_area=cell.max_area,
    )
    return {"object_set": object_set, **fit[object_set].record()}


def _settings_part(entry: EntrySettings, fit: Mapping | None) -> dict:
    """Return the record's ``settings``: the entry's, and an ``"auto"`` patch size's fitted value next to it."""
    found = entry.record()
    if fit is not None:
        found[FITTED_KEY] = {"value": fit["extent"], "source": "fitted", "affects_values": True, "fit": dict(fit)}
    return found


def run_folder(
    run_folder: str | os.PathLike,
    output: str | os.PathLike | None = None,
    *,
    settings: str | os.PathLike | Mapping | None = None,
    experiment_root: str | os.PathLike | None = None,
    masks_root: str | os.PathLike | None = None,
    check: bool = False,
    progress: Callable | None = None,
) -> EntryResult:
    """Patch a validated preprocessing run folder with the settings given (Spec ADR 0007).

    Parameters
    ----------
    run_folder
        The preprocessing run's output folder: the only path needed.
    output
        The output folder; default ``<parent>/<run folder name>__cellpatcher``.
    settings
        An ADR 0011 settings file (TOML, or JSON by its suffix), an earlier entry output (its
        ``morphobricks_entry.json`` settings are taken, source ``record``) or a settings mapping
        (:mod:`cellpatcher.settings`; None: every default). Its ``common.mode`` is the mode run.
    experiment_root, masks_root
        Where the experiment and masks folders are now, only when they moved since the run.
    check
        True: every check and refusal, nothing written. An ``"auto"`` ``cell.patch_size`` is still
        fitted (its masks are read): the fitted side is in the identity a reuse is checked by.
    progress
        Optional ``progress(done, total, leaf)``, called as each output folder is patched
        (``patch_run``'s).

    Returns
    -------
    EntryResult
        The output folder, whether it was reused, and its record.

    Raises
    ------
    RunFolderError, DescriptionRequiredError, DraftRefusedError, RunStoppedError
        ``RunInputs.open``'s refusals, unchanged, before anything else is read.
    ConsumerDimensionsNotAllowedError
        ``R_CONSUMER_DIMENSIONS_NOT_ALLOWED``: a run with a Z-stack (CellPatcher's consumer manifest,
        :func:`cellpatcher.consumer_guard.check_run`), before settings, reuse and any read.
    EntryError
        ``ENTRY_SETTING_MISSING``, ``ENTRY_SETTING_INVALID``, ``ENTRY_OUTPUT_PLACE``,
        ``ENTRY_OUTPUT_EXISTS``, ``ENTRY_OUTPUT_INCOMPLETE`` or ``ENTRY_IDENTITY_UNCERTAIN``.
    PreprocessingCheckError
        The resolver's refusals (``A_*``), with their codes and messages unchanged.
    ResolverVersionError
        ``RESOLVER_VERSION_UNSUPPORTED``.
    FitError
        ``FIT_NO_OBJECT``: ``cell.patch_size = "auto"`` and no plane holds an object the run keeps.
    """
    from morphobricks_preprocessing import reuse_or_refuse

    from cellpatcher.run_request import SUPPORTED_RESOLVER_VERSIONS

    prepared = _prepare(run_folder, output, settings, experiment_root, masks_root)
    found = reuse_or_refuse(  # step 6
        prepared.target, prepared.record, supported_resolver_versions=SUPPORTED_RESOLVER_VERSIONS
    )
    if found is not None or check:
        return found if found is not None else _checked_result(prepared.target, prepared.record)
    return _compute(prepared, progress)


@dataclasses.dataclass(frozen=True)
class _Prepared:
    """An entry run checked and planned, before the reuse check: what :func:`run_folder` computes."""

    inputs: RunInputs
    entry: EntrySettings
    config: object
    target: Path
    record: dict
    fit: Mapping | None


def _prepare(
    run_folder: str | os.PathLike,
    output: str | os.PathLike | None,
    settings: str | os.PathLike | Mapping | None,
    experiment_root: str | os.PathLike | None,
    masks_root: str | os.PathLike | None,
) -> _Prepared:
    """Open the run folder, resolve the settings, check the output place, fit ``"auto"`` and build the record."""
    from morphobricks_preprocessing import (
        ENTRY_FILENAME,
        brick_identity,
        build_record,
        check_entry_record,
        check_output_place,
        default_output,
        resolve_settings,
    )
    from morphobricks_preprocessing.entry_record import recorded_settings, run_folder_part
    from morphobricks_preprocessing.run_inputs import RunInputs

    from cellpatcher.consumer_guard import check_run
    from cellpatcher.moved_settings import renamed

    inputs = RunInputs.open(run_folder, experiment_root, masks_root)  # step 2, refusals unchanged
    check_run(inputs)  # CellPatcher's consumer manifest guard: before settings, reuse and any read (ADR 0009)
    data, recorded = None, None
    if settings is not None and not isinstance(settings, Mapping) and Path(settings).is_dir():
        recorded = renamed(recorded_settings(check_entry_record(Path(settings) / ENTRY_FILENAME)))
        mode = _recorded_mode(recorded)
    else:
        loaded = given_settings(settings)
        mode, data = loaded["common"]["mode"], _run_sections(loaded)
    entry = resolve_settings(with_patch_size(declaration(mode), data), data, inputs=inputs, recorded=recorded)  # step 3
    target = check_output_place(
        output if output is not None else default_output(inputs.output_folder, BRICK_ID),
        inputs.output_folder,
        inputs.experiment_root,
        inputs.masks_root,
    )
    config = entry_config(entry, mode, inputs, target)
    resolver, source, object_set = _request_parts(inputs, config)  # step 4
    fit = None
    if entry.values.get(PATCH_SIZE) == AUTO:  # the run's crop extent, before the reuse check: in the identity
        fit = fitted_patch_size(inputs, config, object_set)
        config.cell = dataclasses.replace(config.cell, patch_size=fit["extent"])
    record = build_record(
        brick=brick_identity(DISTRIBUTION, BRICK_ID),  # step 5: the code identity
        run_folder=run_folder_part(inputs),
        source=source,
        resolver=resolver,
        settings=_settings_part(entry, fit),
        outputs={},
        execution={"failed_images": []},  # the route stops at a failing image: a written output has none
        locations={"experiment_root": str(inputs.experiment_root), "masks_root": _text(inputs.masks_root)},
    )
    return _Prepared(inputs, entry, config, target, record, fit)


def config_for(
    run_folder: str | os.PathLike,
    settings: str | os.PathLike | Mapping,
    *,
    output: str | os.PathLike | None = None,
    experiment_root: str | os.PathLike | None = None,
    masks_root: str | os.PathLike | None = None,
) -> object:
    """Return the :class:`~cellpatcher.CellPatcherConfig` :func:`run_folder` runs with these arguments.

    Every check of :func:`run_folder` before its reuse check, nothing written; an ``"auto"``
    ``cell.patch_size`` is fitted (the config holds the fitted side). The notebook's preview, object
    scan and parameters table use it, so they see what the export runs.
    """
    return _prepare(run_folder, output, settings, experiment_root, masks_root).config


def _recorded_mode(recorded: Mapping[str, object]) -> str:
    """Return the patch mode of an earlier output's settings: its ``common.mode``.

    Raises
    ------
    EntryError
        ``ENTRY_SETTING_INVALID`` for an output that records none (written before ``common.mode``).
    """
    from morphobricks_preprocessing.entry_errors import InvalidSetting, entry_setting_invalid

    if "common.mode" not in recorded:
        raise entry_setting_invalid([InvalidSetting(
            "common.mode",
            "the earlier output records no common.mode: it was written by an older CellPatcher",
            "Write a settings file with cellpatcher settings -o FILE and give it instead.",
        )])
    return str(recorded["common.mode"])


def _text(path: Path | None) -> str | None:
    return None if path is None else str(path)


def _checked_result(target: Path, record: Mapping) -> EntryResult:
    """Return what a check that passed reports: the output it would write, not reused."""
    from morphobricks_preprocessing import EntryResult

    return EntryResult(target, False, record)


def _compute(prepared: _Prepared, progress: Callable | None) -> EntryResult:
    """Run the brick's route into the output folder, created exclusively, then write the record last."""
    from morphobricks_preprocessing import EntryResult, build_record, write_entry_record
    from morphobricks_preprocessing.entry_record import output_files

    from cellpatcher.orchestration import patch_run
    from cellpatcher.pipeline import RUN_CONFIG_FILENAME
    from cellpatcher.settings import save_settings

    inputs, config, entry, target, record, fit = (
        prepared.inputs, prepared.config, prepared.entry, prepared.target, prepared.record, prepared.fit
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir()  # exclusive: a folder made since step 6 is never written into
    try:
        patch_run(inputs.experiment_root, config=config, masks_root=inputs.masks_root, progress=progress)
        if fit is not None:
            _record_fit(target / RUN_CONFIG_FILENAME, fit)
        save_settings(entry.as_settings(), target / SETTINGS_FILE)
        final = build_record(
            brick=record["brick"],
            run_folder=record["run_folder"],
            source=record["source"],
            resolver=record["resolver"],
            settings=record["settings"],
            outputs=output_files(target),
            execution=record["execution"],
            locations=record["locations"],
        )
        write_entry_record(target, final)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)  # only the folder this call created
        raise
    return EntryResult(target, False, final)


def _record_fit(path: Path, fit: Mapping) -> None:
    """Add an ``"auto"`` patch size's fit to ``run_config.json``, as the run wrote it otherwise.

    ``cell.patch_size`` there is the fitted side the run cut (the file loads back as that run);
    ``patch_size_fit`` holds the setting ``"auto"`` and the fit (``config_from_dict`` ignores it).
    """
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    data[FIT_KEY] = {"setting": AUTO, **fit}
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
