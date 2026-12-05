"""CellPatcher's entry on a validated run folder (Spec ADR 0007, revision R2; layer: orchestration).

``cellpatcher.run_folder(run_folder, output=None, *, settings=..., check=False)`` patches a
preprocessing run folder with the settings a person passed, and nothing else: the run folder is the
only path (RE2), every refusal of ``RunInputs.open`` (``RUN_FOLDER_*``, ``A_DESCRIPTION_REQUIRED``,
``A_DRAFT_REFUSED``) and of the resolver is passed on unchanged, and the output is
``<parent>/<run folder name>__cellpatcher`` (RE9) with its record ``morphobricks_entry.json``
written last (RE8). The pieces are preprocessing's, the one implementation of every brick's entry
(ADR 0007 J2-0): the declaration reader, the settings resolution, the record, the code identity and
the reuse-or-refuse rule.

- **The declaration** is CellPatcher's ``defaults.toml`` (ADR 0011) plus ``entry_settings.json``
  (type, allowed values, when required, facts the run records). The **mode** is the settings file's
  one mode section (``cell``, ``grid``, ``random`` or ``whole_fov``), as ``cellpatcher settings -o
  FILE --mode MODE`` writes it: the mode is ADR 0011's selector, never a key, so the declaration of
  a run is ``common`` and that mode's section. ``cell.keep_border_objects`` (a Spec default,
  ``false``; ADR 0012 FP9) is the border setting; ``cell.exclude_border`` is its inverse and is
  refused as a setting of the entry.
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
- **No hidden default** (RE5): ``defaults.toml``'s defaults are never applied to a setting of the
  declaration; only what the settings file gives, an earlier output's settings, a Spec default or a
  value fixed by the folder reaches the run (``ENTRY_SETTING_MISSING`` lists the rest). Inside a
  table setting (``common.filters``, ``export``, ``extraction``, ``matching``, ``normalization``),
  what the file leaves out keeps CellPatcher's default, as ``config_from_settings`` gives it.
- **Same outputs** (E3): the run is the brick's existing route, ``run_patching_condition_repeat_tree``
  with ``combine_metadata=True`` on the run's experiment and masks folders, into the output folder.
- **Publication.** The output folder is created exclusively (it fails when it exists) and the run
  writes into it directly, the record last: ``run_config.json`` records the folder it was written
  to, so a staging folder renamed afterwards would record another path than the output's. A run
  that fails removes the folder it created; a folder without a record is never reused
  (``ENTRY_OUTPUT_INCOMPLETE``).
- **Failed images** (ADR 0007 exit status 3): the record's ``execution.failed_images`` (the key
  fiberfeatures and MorphoRelate record) is ``[]``. CellPatcher's route stops at the first image
  that fails (a failing image aborts ``run_patching_condition_repeat_tree``), so such a run is
  refused and its output removed, never written with failed images.
"""

from __future__ import annotations

import dataclasses
import functools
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
AUTO = "auto"
"""``cell.patch_size``'s one text value in the entry: the run's fitted crop extent (ADR 0012 FP3)."""
PATCH_SIZE, FITTED_KEY = "cell.patch_size", "cell.patch_size_fitted"
FIT_KEY = "patch_size_fit"
"""The top-level ``run_config.json`` key of an ``"auto"`` patch size's fit."""
PATH_KEYS = ("plane_histograms", "manifest", "experiment_root", "masks_root")
"""``common.normalization`` keys the run folder gives: refused as settings of the entry."""


@functools.cache
def _files() -> tuple[str, bytes]:
    """Return the package's ``defaults.toml`` path text and ``entry_settings.json`` bytes."""
    package = resources.files(__package__)
    return str(package / "defaults.toml"), (package / DECLARATION_FILE).read_bytes()


def declaration(mode: str | None = None) -> EntryDeclaration:
    """Return CellPatcher's entry declaration: every section, or ``common`` and ``mode``'s.

    Raises
    ------
    ValueError
        For a mode other than ``cell``, ``grid``, ``random`` or ``whole_fov``.
    """
    import json

    from morphobricks_preprocessing import read_declaration

    from cellpatcher import _brick_settings

    defaults_path, data = _files()
    if mode is None:
        return read_declaration(BRICK_ID, defaults_path, data)
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {list(MODES)}")
    sections = ("common", mode)
    defaults = {s: e for s, e in _brick_settings.read_defaults(defaults_path).items() if s in sections}
    declared = {k: v for k, v in json.loads(data).items() if k.split(".", 1)[0] in sections}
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


def settings_mode(settings: object) -> str:
    """Return the patch mode of a settings file or mapping: its one mode section.

    Raises
    ------
    EntryError
        ``ENTRY_SETTING_MISSING`` when it has no mode section, ``ENTRY_SETTING_INVALID`` when it
        has several, or when it cannot be read.
    """
    from morphobricks_preprocessing.entry_errors import (
        InvalidSetting,
        MissingSetting,
        entry_setting_invalid,
        entry_setting_missing,
    )

    data = _read_given(settings)
    found = [mode for mode in MODES if mode in data]
    if not found:
        help_ = "the patch mode: write the settings file with `cellpatcher settings -o FILE --mode MODE`"
        raise entry_setting_missing(BRICK_ID, [MissingSetting("mode", MODES, help_)])
    if len(found) > 1:
        fix = "Keep one mode section (the mode to run)."
        raise entry_setting_invalid([InvalidSetting("mode", f"the settings hold {len(found)} modes {found}", fix)])
    return found[0]


def _read_given(settings: object) -> Mapping:
    """Return a settings file's content (a mapping is taken as read).

    Raises
    ------
    EntryError
        ``ENTRY_SETTING_INVALID`` when the file cannot be read.
    """
    from morphobricks_preprocessing.entry_errors import InvalidSetting, entry_setting_invalid

    from cellpatcher import _brick_settings

    if isinstance(settings, Mapping):
        return settings
    try:
        return _brick_settings._read(settings)
    except (_brick_settings.SettingsError, OSError) as exc:
        raise entry_setting_invalid([InvalidSetting("settings", str(exc), "Correct the settings file.")]) from exc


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


def _checked_tables(values: Mapping[str, object]) -> None:
    """Refuse the table settings the run folder or the entry gives (``ENTRY_SETTING_INVALID``)."""
    from morphobricks_preprocessing.entry_errors import InvalidSetting, entry_setting_invalid, recorded_fact

    problems = []
    normalization = values.get("common.normalization") or {}
    for key in PATH_KEYS:
        if key in normalization:
            problems.append(recorded_fact(f"common.normalization.{key}", "the run folder (and experiment_root)"))
    if (values.get("common.export") or {}).get("enabled") is False:
        problems.append(
            InvalidSetting("common.export.enabled", "the entry writes its output files", "Leave it out or true.")
        )
    if problems:
        raise entry_setting_invalid(problems)


def entry_config(entry: EntrySettings, mode: str, inputs: RunInputs, output: Path) -> object:
    """Return the :class:`~cellpatcher.CellPatcherConfig` of an entry run (its settings, then the folder's facts)."""
    from cellpatcher.settings import config_from_settings

    sections = entry.as_settings()
    cell = sections.get("cell")
    if cell is not None:
        cell["exclude_border"] = not cell.pop("keep_border_objects")
    common = sections.setdefault("common", {})
    common["preprocessing_run"], common["output_dir"] = str(inputs.output_folder), str(output)
    common["export"] = {**common.get("export", {}), "enabled": True}
    # The normalization inputs are the run's: the file run reads its plane_histograms.parquet, and the
    # experiment and masks folders are the ones the run is opened with (no path is set here).
    return config_from_settings({"settings_version": 1, **sections}, mode)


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
    2026): those touching the border only with ``cell.keep_border_objects = true``, and only those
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
        ``morphobricks_entry.json`` settings are taken, source ``record``) or a settings mapping. It
        holds ``common`` and one mode section, the mode to run.
    experiment_root, masks_root
        Where the experiment and masks folders are now, only when they moved since the run.
    check
        True: every check and refusal, nothing written. An ``"auto"`` ``cell.patch_size`` is still
        fitted (its masks are read): the fitted side is in the identity a reuse is checked by.
    progress
        Optional ``progress(done, total, leaf)``, called as each output folder is patched (the
        ``progress_callback`` of :func:`~cellpatcher.run_patching_condition_repeat_tree`).

    Returns
    -------
    EntryResult
        The output folder, whether it was reused, and its record.

    Raises
    ------
    RunFolderError, DescriptionRequiredError, DraftRefusedError, RunStoppedError
        ``RunInputs.open``'s refusals, unchanged, before anything else is read.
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

    inputs = RunInputs.open(run_folder, experiment_root, masks_root)  # step 2, refusals unchanged
    given, recorded = settings, None
    if settings is not None and not isinstance(settings, Mapping) and Path(settings).is_dir():
        earlier = check_entry_record(Path(settings) / ENTRY_FILENAME)
        given, recorded = None, recorded_settings(earlier)
    data = None if given is None else _read_given(given)
    mode = settings_mode(data if data is not None else _sections(recorded or {}))
    entry = resolve_settings(with_patch_size(declaration(mode), data), data, inputs=inputs, recorded=recorded)  # step 3
    _checked_tables(entry.values)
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


def settings_for(config: object) -> dict:
    """Return the entry settings of a :class:`~cellpatcher.CellPatcherConfig`: what :func:`run_folder` takes.

    ``common`` and the config's mode section, without the settings the run folder gives (the
    declaration's recorded facts and the normalization paths); ``cell.exclude_border`` becomes
    ``cell.keep_border_objects`` and export is on (the entry writes its output files).
    """
    import json

    from cellpatcher.settings import settings_from_config

    data = json.loads(json.dumps(settings_from_config(config)))  # lists, as a settings file gives them
    facts = {key for key, item in json.loads(_files()[1]).items() if "recorded_fact" in item}
    found: dict = {"settings_version": data["settings_version"]}
    for section in ("common", config.mode):
        found[section] = {k: v for k, v in data.get(section, {}).items() if f"{section}.{k}" not in facts}
    if config.mode == "cell":
        found["cell"]["keep_border_objects"] = not config.cell.exclude_border
    common = found["common"]
    common["export"] = {**common.get("export", {}), "enabled": True}
    if "normalization" in common:
        common["normalization"] = {k: v for k, v in common["normalization"].items() if k not in PATH_KEYS}
    return found


def _sections(recorded: Mapping[str, object]) -> dict:
    """Return recorded settings (``<section>.<key>`` -> value) as sections, to find their mode."""
    found: dict = {}
    for key in recorded:
        section, name = key.split(".", 1)
        found.setdefault(section, {})[name] = recorded[key]
    return found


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

    from cellpatcher import _brick_settings
    from cellpatcher.orchestration import run_patching_condition_repeat_tree
    from cellpatcher.pipeline import RUN_CONFIG_FILENAME

    inputs, config, entry, target, record, fit = (
        prepared.inputs, prepared.config, prepared.entry, prepared.target, prepared.record, prepared.fit
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir()  # exclusive: a folder made since step 6 is never written into
    try:
        run_patching_condition_repeat_tree(
            inputs.experiment_root,
            config=config,
            mask_root_path=inputs.masks_root,
            combine_metadata=True,
            progress_callback=progress,
        )
        if fit is not None:
            _record_fit(target / RUN_CONFIG_FILENAME, fit)
        _brick_settings.save_settings({"settings_version": 1, **entry.as_settings()}, target / SETTINGS_FILE)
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
