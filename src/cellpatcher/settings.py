"""Load, change and save CellPatcher's settings: the one file every route runs (layer: io).

Every route takes the same steps: load the settings, change what is needed, then patch::

    from cellpatcher import run_folder
    from cellpatcher.settings import load_settings, save_settings, update_settings

    settings = load_settings("cellpatcher.toml")   # or load_settings(): every default
    settings = update_settings(settings, {"common": {"mode": "grid"}, "grid": {"tile_size": 64}})
    run_folder("experiment__preprocessing", settings=settings)
    save_settings(settings, "cellpatcher.toml")

``cellpatcher settings -o FILE`` writes the same file and ``cellpatcher run RUN --settings FILE
--set grid.tile_size=64`` runs it; the notebook starts from :func:`default_settings` and changes it
from its widgets; :func:`cellpatcher.run_patching` takes the same settings for arrays in memory.
A brick that patches with CellPatcher does the same.

The file (``defaults.toml`` declares every setting, its default, unit and help):

- ``[common]``: what every mode uses: ``mode`` (the patch mode, ``cell``, ``grid``, ``random`` or
  ``whole_fov``), the plane settings and the sub-tables ``filters``, ``export``,
  ``extraction``, ``matching`` and ``normalization``;
- ``[cell]``, ``[grid]``, ``[random]``, ``[whole_fov]``: what only that mode uses. A file holds
  every section; the sections of the other modes are kept, checked, and not used.

So ``common`` overlaid with the mode's section (:func:`request_parameters`) is exactly what one
run uses. The cell-only settings that the config keeps in shared places (:data:`CELL_ONLY`:
``object_set``, ``mask_id``, ``apply_mask``, ``mask_fill_value``) are in ``[cell]`` and reach
the config in cell mode only.

Only choices are settings. What a run folder records (each image's condition and repeats, the
axes, the statistics and the folders: ``CommonConfig.condition``, ``image_axes``,
``normalization.plane_histograms``, ...), where the output goes, and whether it is exported (a run
folder always is, arrays in memory never are) are not, and are refused naming the reason.
:func:`config_from_settings` gives the :class:`~cellpatcher.CellPatcherConfig` they make; its other
fields stay at their defaults (the run folder or the in-memory call sets them).

A setting that is None by default is *off*: it is absent until set, and setting it back to None
removes it (TOML has no null). The old scope word ``image`` is read as ``fov`` and never written.

**Old files stay readable:** a settings file without ``common.mode`` (its one mode section is the mode),
a JSON config of CellPatcher before v0.10.0, and a ``run_config.json`` are read as settings; what
in them is not a setting is left out, ``cell.exclude_border`` becomes
``cell.keep_border_objects``, and the cell-only fields move to ``[cell]``.
"""

from __future__ import annotations

import copy
import functools
import json
import os
from collections.abc import Mapping
from dataclasses import MISSING, asdict, fields
from importlib import resources
from pathlib import Path
from typing import Any

from morphobricks_normalization.scope_words import canonical_scope

from cellpatcher import _brick_settings
from cellpatcher.config import (
    CellConfig,
    CellPatcherConfig,
    CommonConfig,
    ExportConfig,
    ExtractionConfig,
    FilterConfig,
    GridConfig,
    MatchConfig,
    NormalizationConfig,
    RandomConfig,
    WholeFOVConfig,
)
from cellpatcher.setting_checks import MODES

DEFAULTS_FILE = "defaults.toml"
"""The package-data file that declares every setting, its default, unit and help."""
COMMON = _brick_settings.COMMON
MODE = "mode"
"""The ``common`` setting that picks the patch mode."""
SUB_TABLES: dict[str, type] = {
    "filters": FilterConfig,
    "export": ExportConfig,
    "extraction": ExtractionConfig,
    "matching": MatchConfig,
    "normalization": NormalizationConfig,
}
"""The shared sub-tables of ``common``: key, and the dataclass of its fields."""
MODE_SECTIONS: dict[str, type] = {
    "cell": CellConfig,
    "grid": GridConfig,
    "random": RandomConfig,
    "whole_fov": WholeFOVConfig,
}
"""One section per patch mode, and its dataclass."""
CELL_ONLY: dict[str, tuple[str | None, str]] = {
    "object_set": (None, "object_set"),
    "mask_id": ("matching", "mask_id"),
    "apply_mask": ("extraction", "apply_mask"),
    "mask_fill_value": ("extraction", "mask_fill_value"),
}
"""Settings of ``[cell]`` that the config keeps in ``common`` (sub-table None) or a shared sub-table."""
NOT_SETTINGS: dict[str, str] = {
    "common.image_axes": "the run folder records each image's axes (in memory: the run_patching call's)",
    "common.mask_axes": "the run folder records each mask's axes (in memory: the run_patching call's)",
    "common.output_dir": "the output folder is run_folder's output (--output)",
    "common.extract_arrays": "run_patching in memory keeps the arrays, a run folder writes files",
    "common.preprocessing_run": "the run folder is run_folder's first argument",
    "common.condition": "the run folder records each image's condition (in memory: image_metadata)",
    "common.biological_repeat": "the run folder records each image's biological repeat (in memory: image_metadata)",
    "common.technical_repeat": "the run folder records each image's technical repeat (in memory: image_metadata)",
    "common.export.enabled": "a run folder is always exported, arrays in memory never are",
    "common.normalization.plane_histograms": "the run folder's statistics are used",
    "common.normalization.manifest": "the run folder's manifest is used",
    "common.normalization.experiment_root": "run_folder's experiment_root says where a moved experiment is",
    "common.normalization.masks_root": "run_folder's masks_root says where a moved masks folder is",
    "cell.exclude_border": "write cell.keep_border_objects (its inverse)",
    **{
        f"{COMMON}.{name}" if table is None else f"{COMMON}.{table}.{name}": f"cell mode only: write cell.{name}"
        for name, (table, _) in CELL_ONLY.items()
    },
}
"""Config fields that are not settings, and why: refused in a settings file or change."""
SettingsError = _brick_settings.SettingsError

__all__ = [
    "CELL_ONLY",
    "DEFAULTS_FILE",
    "MODE",
    "MODE_SECTIONS",
    "NOT_SETTINGS",
    "SUB_TABLES",
    "SettingsError",
    "config_from_settings",
    "default_settings",
    "in_memory_config",
    "load_settings",
    "request_parameters",
    "save_settings",
    "settings_from_config",
    "settings_text",
    "update_settings",
]


def default_settings(mode: str | None = None) -> dict[str, Any]:
    """Return every setting at its default, with ``mode`` (None: the default mode, ``cell``).

    Raises
    ------
    ValueError
        For a mode other than ``cell``, ``grid``, ``random`` or ``whole_fov``.
    """
    settings = _brick_settings.default_settings(_defaults())
    if mode is not None:
        settings[COMMON][MODE] = _checked_mode(mode)
    return settings


def load_settings(
    path_or_mapping: str | os.PathLike | Mapping | None = None, mode: str | None = None
) -> dict[str, Any]:
    """Return a settings file or mapping merged onto the defaults, every value checked.

    Parameters
    ----------
    path_or_mapping
        A TOML settings file (JSON by its ``.json`` suffix) or a mapping of the same shape; it may
        set only what it changes (``{"common": {"mode": "grid"}, "grid": {"tile_size": 64}}``). Old files are
        read too (see the module). None gives :func:`default_settings`.
    mode
        The patch mode, replacing the file's (None: the file's ``common.mode``, else ``cell``).

    Returns
    -------
    dict
        Every setting: ``common`` and every mode section.

    Raises
    ------
    ValueError
        A ``SettingsError`` for an unknown section or key, a key that is not a setting (naming
        why) or another ``settings_version``, otherwise the config dataclasses' message.
    """
    if path_or_mapping is None:
        return default_settings(mode)
    data = _brick_settings._read(path_or_mapping)
    if _is_config_file(data):
        data = _from_config_file(data, None if isinstance(path_or_mapping, Mapping) else str(path_or_mapping))
    elif _is_v0_10_file(data):
        data = _from_v0_10_file(data)
    _brick_settings._version(data, "settings")
    common = data.setdefault(COMMON, {})
    if isinstance(common, dict) and MODE not in common:  # a file of one mode section is that mode
        found = [section for section in data if section in MODE_SECTIONS]
        if len(found) == 1:
            common[MODE] = found[0]
    if mode is not None:
        common[MODE] = mode
    return update_settings(default_settings(), data)


def update_settings(settings: Mapping, changes: Mapping) -> dict[str, Any]:
    """Return ``settings`` with ``changes`` merged in (the "change" step), every value checked.

    ``changes`` has the shape of a settings file: ``{"common": {"mode": "grid"}}``, ``{"grid": {"tile_size":
    64}}``, or ``{"common": {"normalization": {"enabled": True, "scope": "fov"}}}`` (a sub-table is
    merged key by key). Setting an off-by-default setting to None turns it off again. The same
    refusals as :func:`load_settings`; ``settings`` itself is left unchanged.
    """
    changes = copy.deepcopy(dict(changes))
    if MODE in changes:
        raise SettingsError(f"the patch mode is a setting of [common]: write common.mode = {changes[MODE]!r}")
    _refuse_not_settings(changes)
    off = _pop_off_sub_table_keys(changes)
    merged = _brick_settings.update_settings(settings, changes, _defaults())
    for name, values in off.items():
        merged[COMMON].setdefault(name, {}).update(values)
    return _checked(merged)


def save_settings(settings: Mapping, path: str | os.PathLike) -> Path:
    """Write the settings to ``path`` (TOML, or JSON by suffix), atomically; return the path.

    The sections ``settings`` holds are written whole (a setting they lack with its default), every
    value checked; the vendored module reads the text back before it replaces anything. A value
    None that is not a default (``random.seed = None``) cannot be written to TOML: save it as
    ``.json``.
    """
    sections = [section for section in settings if section != "settings_version"]
    whole = update_settings(_brick_settings.default_settings(_defaults(), sections), settings)
    return _brick_settings.save_settings(whole, path)


def settings_text(settings: Mapping) -> str:
    """Return ``settings`` as the text of a TOML settings file, each setting with its help.

    The template ``cellpatcher settings -o`` writes: an off setting is written as a comment, so the
    file lists every setting there is.
    """
    defaults = _defaults()
    lines = [
        "# CellPatcher settings: change what you need, then `cellpatcher run RUN_FOLDER --settings FILE`.",
        "# Only [common] and the section of common.mode are used.",
        f"settings_version = {_brick_settings.SETTINGS_VERSION}",
    ]
    for section, table in settings.items():
        if section == "settings_version":
            continue
        lines += ["", f"[{section}]"]
        for key, entry in defaults[section].items():
            unit = f" [{entry.unit}]" if entry.unit and entry.unit != "1" else ""
            lines.append(f"# {entry.help}{unit}")
            if key in table:
                lines.append(f"{key} = {_brick_settings._toml_value(table[key], f'{section}.{key}')}")
            else:
                lines.append(f"# {key} =   (off: uncomment and set a value to use it)")
    return "\n".join(lines) + "\n"


def request_parameters(settings: Mapping, mode: str | None = None) -> dict[str, Any]:
    """Return the flat parameters of one run: ``common`` overlaid with the mode's section.

    ``mode`` None: the settings' ``common.mode``.
    """
    mode = _mode_of(settings, mode)
    return _brick_settings.request_parameters(settings, mode if mode in settings else None)


def config_from_settings(settings: Mapping, mode: str | None = None) -> CellPatcherConfig:
    """Return the :class:`~cellpatcher.CellPatcherConfig` the settings make.

    ``mode`` None: the settings' ``common.mode``. Every mode section the settings hold is kept in its
    field of the config, and a section they lack is at its defaults; the fields that are not
    settings (:data:`NOT_SETTINGS`) are at theirs, and those of :data:`CELL_ONLY` outside cell
    mode too. Every value is checked by the dataclasses.

    Raises
    ------
    ValueError
        For an unknown mode, or a value the config refuses (``TypeError`` for an unknown key).
    """
    mode = _mode_of(settings, mode)
    parameters = request_parameters(settings, mode)
    common = {field.name: parameters[field.name] for field in fields(CommonConfig) if field.name in parameters}
    tables = {name: dict(parameters.get(name, {})) for name in SUB_TABLES}
    for name, (table, field_name) in CELL_ONLY.items():
        if mode == "cell" and table is not None and name in parameters:
            tables[table][field_name] = parameters[name]
    built = {name: kind(**tables[name]) for name, kind in SUB_TABLES.items()}
    for name, kind in MODE_SECTIONS.items():
        values = dict(parameters if name == mode else settings.get(name, {}))
        if name == "cell" and "keep_border_objects" in values:
            values["exclude_border"] = not values.pop("keep_border_objects")
        built[name] = kind(**{field.name: values[field.name] for field in fields(kind) if field.name in values})
    return CellPatcherConfig(mode=mode, common=CommonConfig(**common), **built)


def in_memory_config(
    settings: str | os.PathLike | Mapping | None = None, mode: str | None = None, config: object = None
) -> CellPatcherConfig:
    """Return the config :func:`cellpatcher.run_patching` runs with ``settings=`` and ``mode=``.

    :func:`load_settings` of them, with the patch arrays kept in memory (``extract_arrays``);
    nothing is exported. Each image's labels come from ``run_patching``'s ``image_metadata``.

    Raises
    ------
    TypeError
        When ``config`` is given too: give the settings or a config.
    """
    if config is not None:
        raise TypeError("give settings (and mode) or config, not both.")
    found = config_from_settings(load_settings(settings, mode))
    found.common.extract_arrays = True
    return found


def settings_from_config(config: CellPatcherConfig) -> dict[str, Any]:
    """Return the settings of ``config``: its mode and every section, without what is not a setting.

    ``config_from_settings(settings_from_config(c))`` equals ``c`` but for the fields of
    :data:`NOT_SETTINGS`, which it leaves at their defaults. Off-by-default settings that are None
    are left out.
    """
    data = json.loads(json.dumps(asdict(config), default=list))  # lists, as a file reads them back
    common = {key: data["common"][key] for key in _defaults()[COMMON] if key in data["common"]}
    for name in SUB_TABLES:
        common[name] = {k: v for k, v in data[name].items() if f"{COMMON}.{name}.{k}" not in NOT_SETTINGS}
    common = {MODE: config.mode, **common}
    settings: dict[str, Any] = {"settings_version": _brick_settings.SETTINGS_VERSION, COMMON: common}
    for name in MODE_SECTIONS:
        settings[name] = {k: v for k, v in data[name].items() if f"{name}.{k}" not in NOT_SETTINGS}
    settings["cell"].update(_cell_only(data["common"], data))
    settings["cell"]["keep_border_objects"] = not config.cell.exclude_border
    return _without_off_values(settings)


# Internals.


@functools.cache
def _defaults() -> dict[str, dict[str, _brick_settings.Entry]]:
    """Return the declared settings of the package's ``defaults.toml`` (read once)."""
    with resources.as_file(resources.files(__package__) / DEFAULTS_FILE) as path:
        return _brick_settings.read_defaults(path)


def _checked_mode(mode: object) -> str:
    if mode not in MODES:
        raise SettingsError(f"common.mode must be one of {', '.join(MODES)}; got {mode!r}.")
    return str(mode)


def _mode_of(settings: Mapping, mode: str | None) -> str:
    """Return ``mode``, or the settings' ``common.mode`` (default ``cell``), checked."""
    if mode is None:
        mode = settings.get(COMMON, {}).get(MODE, _defaults()[COMMON][MODE].default)
    return _checked_mode(mode)


def _refuse_not_settings(changes: Mapping) -> None:
    """Refuse a key that is a config field but not a setting, naming why (:data:`NOT_SETTINGS`)."""
    found = []
    for section, table in changes.items():
        if not isinstance(table, Mapping):
            continue
        for key, value in table.items():
            found.append(f"{section}.{key}")
            if section == COMMON and key in SUB_TABLES and isinstance(value, Mapping):
                found += [f"{section}.{key}.{name}" for name in value]
    refused = [name for name in found if name in NOT_SETTINGS]
    if refused:
        reasons = "; ".join(f"{name}: {NOT_SETTINGS[name]}" for name in refused)
        raise SettingsError(f"not a setting: {reasons}")


def _field_default(field: object) -> object:
    """Return a dataclass field's default (its factory's value), or MISSING."""
    if field.default is not MISSING:
        return field.default
    if field.default_factory is not MISSING:
        return field.default_factory()
    return MISSING


def _off_fields(kind: type) -> set[str]:
    """Return the fields of a dataclass whose default is None (off unless set)."""
    return {field.name for field in fields(kind) if _field_default(field) is None}


def _pop_off_sub_table_keys(changes: dict) -> dict[str, dict]:
    """Take the off-by-default fields of the sub-tables out of ``changes``; return them.

    Every key a sub-table change names is checked against its dataclass first, so an unknown key
    is refused here, naming it, as the vendored module would.
    """
    common = changes.get(COMMON)
    if not isinstance(common, Mapping):
        return {}
    common = dict(common)
    off: dict[str, dict] = {}
    for name, kind in SUB_TABLES.items():
        table = common.get(name)
        if not isinstance(table, Mapping):
            continue
        known = [field.name for field in fields(kind) if f"{COMMON}.{name}.{field.name}" not in NOT_SETTINGS]
        unknown = sorted(str(key) for key in table if key not in known)
        if unknown:
            raise SettingsError(f"common.{name}.{unknown[0]} is not a known key; known: {sorted(known)}")
        off_names = _off_fields(kind)
        off[name] = {key: value for key, value in table.items() if key in off_names}
        common[name] = {key: value for key, value in table.items() if key not in off_names}
    changes[COMMON] = common
    return off


def _without_off_values(settings: dict) -> dict:
    """Return ``settings`` without the None values of off-by-default settings (they are the default)."""
    for section, table in settings.items():
        if section == "settings_version" or not isinstance(table, dict):
            continue
        for key in [key for key, value in table.items() if value is None]:
            entry = _defaults()[section].get(key)
            if entry is not None and not entry.has_default:
                del table[key]
        if section != COMMON:
            continue
        for name, kind in SUB_TABLES.items():
            sub = table.get(name)
            if isinstance(sub, dict):
                for key in _off_fields(kind) & {key for key, value in sub.items() if value is None}:
                    del sub[key]
    return settings


def _checked(settings: dict) -> dict[str, Any]:
    """Return ``settings`` with off values removed and the scope word canonical, once the config accepts them.

    Every mode section held is checked with its own dataclass, and ``common`` with every sub-table.
    """
    settings = _without_off_values(settings)
    normalization = settings.get(COMMON, {}).get("normalization")
    if isinstance(normalization, dict) and "scope" in normalization:  # "image" is read as "fov", never kept
        normalization["scope"] = canonical_scope(normalization["scope"], "The settings", stacklevel=5)
    _mode_of(settings, None)
    for mode in [section for section in settings if section in MODE_SECTIONS] or [_mode_of(settings, None)]:
        config_from_settings(settings, mode)
    return settings


def _is_config_file(data: Mapping) -> bool:
    """Return whether ``data`` is an old config JSON or ``run_config.json`` rather than settings.

    Those have ``run_config_version`` or the shared sections at the top level; one without its
    version is refused by :func:`_from_config_file` with the reason.
    """
    if "settings_version" in data:
        return False
    return "run_config_version" in data or any(name in data for name in SUB_TABLES)


def _from_config_file(data: Mapping, where: str | None) -> dict[str, Any]:
    """Return an old JSON config or ``run_config.json`` (``run_config_version`` 2) as settings.

    ``common`` keeps its settings, the shared sections move under it as sub-tables, and the mode
    sections and ``mode`` stay; what is not a setting, and the record's other keys, are left out.
    """
    from cellpatcher.run_config_file import run_config_version

    run_config_version(data, where or "The config")
    common = {key: value for key, value in (data.get(COMMON) or {}).items() if key in _defaults()[COMMON]}
    for name in SUB_TABLES:
        if name in data:
            common[name] = {k: v for k, v in data[name].items() if f"{COMMON}.{name}.{k}" not in NOT_SETTINGS}
    if data.get(MODE) is not None:
        common[MODE] = data[MODE]
    settings: dict[str, Any] = {"settings_version": _brick_settings.SETTINGS_VERSION, COMMON: common}
    for name in MODE_SECTIONS:
        if name in data:
            settings[name] = {k: v for k, v in data[name].items() if f"{name}.{k}" not in NOT_SETTINGS}
    cell_only = _cell_only(data.get(COMMON) or {}, data)
    if cell_only:
        settings.setdefault("cell", {}).update(cell_only)
    if "exclude_border" in data.get("cell", {}):
        settings["cell"]["keep_border_objects"] = not data["cell"]["exclude_border"]
    return _without_off_values(settings)


V0_10_TEMPLATE_VALUES: dict[str, object] = {
    "common.image_axes": "YX",
    "common.mask_axes": "YX",
    "common.extract_arrays": False,
    "common.condition": "single",
    "common.biological_repeat": "single",
    "common.technical_repeat": "single",
    "common.export.enabled": True,
}
"""The run facts v0.10.0's settings files hold at these values (its template and ``settings_used.toml``)."""


def _is_v0_10_file(data: Mapping) -> bool:
    """Return whether ``data`` is a settings file of v0.10.0.

    Every one (its template, ``settings_used.toml``, an output's record) holds ``common.export.enabled``
    and ``common.extraction.apply_mask`` and no ``common.mode``; a file of this format holds none of
    them, and a key misplaced in one is refused, naming its place.
    """
    common = data.get(COMMON)
    if not isinstance(common, Mapping) or MODE in common:
        return False
    export, extraction = common.get("export"), common.get("extraction")
    return isinstance(export, Mapping) and "enabled" in export and isinstance(extraction, Mapping) and (
        "apply_mask" in extraction
    )


def _from_v0_10_file(data: Mapping) -> dict[str, Any]:
    """Return a settings file of v0.10.0 (no ``common.mode``) in this format.

    v0.10.0 wrote the run facts of :data:`V0_10_TEMPLATE_VALUES` at those values, the cell-only
    settings in ``[common]`` and ``cell.exclude_border``: the run facts at those values are left out
    (any other value is still refused, naming why), the cell-only settings move to ``[cell]`` and
    ``exclude_border`` becomes ``keep_border_objects``. Its mode is its one mode section, and its
    ``"<CHOOSE: ...>"`` values (``cellpatcher settings -o --run-folder``) are settings left unset.
    """
    from morphobricks_preprocessing.entry_settings import PLACEHOLDER

    settings = _without_placeholders(data, PLACEHOLDER)
    common = settings.get(COMMON)
    if not isinstance(common, dict):
        return settings
    found = [section for section in settings if section in MODE_SECTIONS]
    if len(found) == 1:  # its mode, taken before the cell-only settings add a [cell] section
        common[MODE] = found[0]
    tables = {name: dict(common[name]) for name in SUB_TABLES if isinstance(common.get(name), Mapping)}
    common.update(tables)
    for key, value in V0_10_TEMPLATE_VALUES.items():
        path = key.split(".")[1:]
        place = common if len(path) == 1 else tables.get(path[0], {})
        if place.get(path[-1], object()) == value and type(place[path[-1]]) is type(value):
            del place[path[-1]]
    cell_only = _cell_only(common, tables)
    if cell_only:
        for name, (table, field_name) in CELL_ONLY.items():
            if name in cell_only:
                del (common if table is None else tables[table])[field_name]
        cell = settings.setdefault("cell", {})
        if isinstance(cell, dict):
            for name, value in cell_only.items():
                cell.setdefault(name, value)
    cell = settings.get("cell")
    if isinstance(cell, dict) and "exclude_border" in cell and "keep_border_objects" not in cell:
        cell["keep_border_objects"] = not cell.pop("exclude_border")
    return settings


def _without_placeholders(data: Mapping, placeholder: str) -> dict[str, Any]:
    """Return a copy of ``data`` without the ``"<CHOOSE: ...>"`` values v0.10.0 wrote for settings left unset."""
    return {
        key: _without_placeholders(value, placeholder) if isinstance(value, Mapping) else value
        for key, value in data.items()
        if not (isinstance(value, str) and value.startswith(placeholder))
    }


def _cell_only(common: Mapping, tables: Mapping) -> dict[str, Any]:
    """Return the :data:`CELL_ONLY` values a config holds in ``common`` and its shared tables, by setting name."""
    found = {}
    for name, (table, field_name) in CELL_ONLY.items():
        source = common if table is None else (tables.get(table) or {})
        if field_name in source:
            found[name] = source[field_name]
    return found
