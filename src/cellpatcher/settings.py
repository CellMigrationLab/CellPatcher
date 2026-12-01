"""Load, modify and save CellPatcher's settings (MorphoBricks-Spec ADR 0011; layer: io).

The five functions every MorphoBricks brick exposes under the same names, built on the vendored
``_brick_settings`` module (never edited here)::

    from cellpatcher import settings as cp_settings

    settings = cp_settings.load_settings("cellpatcher.toml", mode="grid")   # or None: defaults
    settings = cp_settings.update_settings(settings, {"grid": {"tile_size": 64}})
    cp_settings.save_settings(settings, "settings_used/cellpatcher.toml")
    config = cp_settings.config_from_settings(settings, "grid")
    run_patching_pipeline("./images", config=config)

The defaults are declared once, in the package's ``defaults.toml`` (``tests/test_settings.py``
keeps it equal to the config dataclasses). Its sections:

- ``common``: what every patch mode shares: :class:`~cellpatcher.config.CommonConfig`'s fields,
  and the sub-tables ``filters``, ``export``, ``extraction``, ``matching`` and
  ``normalization``, each a mapping of its dataclass's fields (``export.enabled`` and
  ``normalization.enabled`` stay apart);
- one section per patch mode: ``cell``, ``grid``, ``random``, ``whole_fov``.

The mode is the **selector** (``request_parameters(settings, mode)``: ``common`` overlaid with
the mode's section), never a key of the file.

A setting that is None by default is *off*: it is absent from the settings until a file or
change sets it, and setting it back to None removes it again (TOML has no null; the vendored
module never drops an explicit None, so this module does it only where None is the default).
Inside a sub-table such a field (``normalization.plane_histograms``, ``extraction.output_size``,
...) is not in the declared default mapping, so it is checked against its dataclass here and
merged after the vendored module has merged the rest.

Every value is checked by the config dataclasses whenever settings are loaded, updated or saved.
The old scope word ``image`` is read as ``fov`` (normalization v0.9.0) and never written.

**Old files stay readable forever:** a JSON config written by ``save_default_config`` or
``save_config_for_mode``, or a ``run_config.json`` (``run_config_version`` 2), is read by
:func:`load_settings` as settings: its sections are moved under ``common`` or kept as mode
sections, and the run record's other keys (``preprocessing``, ``mask_conversions``,
``normalization_inputs``, ``normalization_settings``) and its ``mode`` are ignored, as
``load_config`` always ignored them.
"""

from __future__ import annotations

import copy
import functools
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
"""The package-data file that declares every setting, its default, unit and help (ADR 0011)."""
COMMON = _brick_settings.COMMON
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
SettingsError = _brick_settings.SettingsError

__all__ = [
    "DEFAULTS_FILE",
    "MODE_SECTIONS",
    "SUB_TABLES",
    "SettingsError",
    "config_from_settings",
    "default_settings",
    "load_settings",
    "request_parameters",
    "save_settings",
    "settings_from_config",
    "update_settings",
]


# ADR 0011: load, modify, save; the same five names in every brick's ``<package>.settings``.


def default_settings(mode: str | None = None) -> dict[str, Any]:
    """Return the settings at their defaults: ``common`` and ``mode``'s section (every mode when None).

    Raises
    ------
    ValueError
        For a mode other than ``cell``, ``grid``, ``random`` or ``whole_fov``.
    """
    return _brick_settings.default_settings(_defaults(), _sections(mode))


def load_settings(
    path_or_mapping: str | os.PathLike | Mapping | None = None, mode: str | None = None
) -> dict[str, Any]:
    """Return a settings file or mapping merged onto the defaults, every value checked.

    Parameters
    ----------
    path_or_mapping
        A TOML settings file (JSON by its ``.json`` suffix) or a mapping of the same shape
        (``{"common": {"normalization": {"scope": "fov"}}, "grid": {"tile_size": 64}}``); it may
        set only what it changes. An old JSON config or ``run_config.json`` (with
        ``run_config_version``) is read too (see the module). None gives :func:`default_settings`.
    mode
        The patch mode whose section is wanted besides ``common`` (None: every mode). Sections
        the source sets are kept as well.

    Returns
    -------
    dict
        The whole effective settings, for :func:`update_settings`, :func:`save_settings` and
        :func:`request_parameters`.

    Raises
    ------
    ValueError
        A ``SettingsError`` for an unknown section or key or another ``settings_version``,
        otherwise the config dataclasses' message for a value they refuse.
    """
    if path_or_mapping is None:
        return default_settings(mode)
    data = _brick_settings._read(path_or_mapping)  # the one reader of files: the vendored module's
    if _is_config_file(data):
        data = _from_config_file(data, str(path_or_mapping) if not isinstance(path_or_mapping, Mapping) else None)
    _brick_settings._version(data, "settings")
    sections = [section for section in data if section != "settings_version"]
    unknown = [section for section in sections if section not in _defaults()]
    if unknown:
        raise SettingsError(f"unknown sections {unknown}; known: {sorted(_defaults())}")
    wanted = list(dict.fromkeys([*(_sections(mode) or _defaults()), *sections]))
    return update_settings(_brick_settings.default_settings(_defaults(), wanted), data)


def update_settings(settings: Mapping, changes: Mapping) -> dict[str, Any]:
    """Return ``settings`` with ``changes`` merged in (the "modify" step), every value checked.

    ``changes`` has the shape of a settings file: ``{"grid": {"tile_size": 64}}``, or
    ``{"common": {"normalization": {"enabled": True, "scope": "fov"}}}`` (a sub-table is merged
    key by key). Setting an off-by-default setting to None turns it off again. The same refusals
    as :func:`load_settings`; ``settings`` itself is left unchanged.
    """
    changes = copy.deepcopy(dict(changes))
    off = _pop_off_sub_table_keys(changes)
    merged = _brick_settings.update_settings(settings, changes, _defaults())
    for name, values in off.items():
        table = merged[COMMON].setdefault(name, {})
        table.update(values)
    return _checked(merged)


def save_settings(settings: Mapping, path: str | os.PathLike) -> Path:
    """Write the whole settings to ``path`` (TOML, or JSON by suffix), atomically; return the path.

    Every section, key and value is checked first, and a setting of ``common`` or of a mode
    section ``settings`` holds that it lacks is written with its default. The old scope word
    ``image`` is written ``fov``. A value None that is not a default (``random.seed = None``)
    cannot be written to TOML: save it as ``.json``.
    """
    sections = [section for section in settings if section != "settings_version"]
    whole = update_settings(_brick_settings.default_settings(_defaults(), sections), settings)
    return _brick_settings.save_settings(whole, path)


def request_parameters(settings: Mapping, mode: str | None = None) -> dict[str, Any]:
    """Return the flat parameters of one run: ``common`` overlaid with ``mode``'s section.

    The same values whether CellPatcher runs alone or through MorphoFeature (ADR 0011);
    :func:`config_from_settings` builds the run's config from them.
    """
    if mode is not None:
        _sections(mode)
    return _brick_settings.request_parameters(settings, mode)


# The settings and the config dataclasses.


def config_from_settings(settings: Mapping, mode: str = "cell") -> CellPatcherConfig:
    """Return the :class:`~cellpatcher.CellPatcherConfig` of ``mode`` with ``settings``.

    ``common`` and ``mode``'s section come from :func:`request_parameters`; another mode's
    section the settings hold is kept in its field of the config, and a section they lack
    (``mode``'s too) is at its defaults. Every value is checked by the dataclasses.

    Raises
    ------
    ValueError
        For an unknown mode, or a value the config refuses (``TypeError`` for an unknown key).
    """
    _sections(mode)
    parameters = request_parameters(settings, mode if mode in settings else None)
    common = {field.name: parameters[field.name] for field in fields(CommonConfig) if field.name in parameters}
    built = {name: kind(**parameters.get(name, {})) for name, kind in SUB_TABLES.items()}
    for name, kind in MODE_SECTIONS.items():
        values = parameters if name == mode else settings.get(name, {})
        built[name] = kind(**{field.name: values[field.name] for field in fields(kind) if field.name in values})
    return CellPatcherConfig(mode=mode, common=CommonConfig(**common), **built)


def settings_from_config(config: CellPatcherConfig) -> dict[str, Any]:
    """Return the settings of every section of ``config`` (its mode is the selector, not kept).

    The inverse of :func:`config_from_settings`: ``config_from_settings(settings_from_config(c),
    c.mode) == c``. Off-by-default settings that are None are left out.
    """
    data = asdict(config)
    common = {field.name: data["common"][field.name] for field in fields(CommonConfig)}
    for name in SUB_TABLES:
        common[name] = data[name]
    settings: dict[str, Any] = {"settings_version": _brick_settings.SETTINGS_VERSION, COMMON: common}
    for name in MODE_SECTIONS:
        settings[name] = data[name]
    return _without_off_values(settings)


# Internals.


@functools.cache
def _defaults() -> dict[str, dict[str, _brick_settings.Entry]]:
    """Return the declared settings of the package's ``defaults.toml`` (read once)."""
    with resources.as_file(resources.files(__package__) / DEFAULTS_FILE) as path:
        return _brick_settings.read_defaults(path)


def _sections(mode: str | None) -> list[str] | None:
    """Return the sections of ``mode`` (``common`` and its own), None for every section."""
    if mode is None:
        return None
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}; got {mode!r}.")
    return [COMMON, mode]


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
        known = [field.name for field in fields(kind)]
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
    for mode in [section for section in settings if section in MODE_SECTIONS] or ["cell"]:
        config_from_settings(settings, mode)
    return settings


def _is_config_file(data: Mapping) -> bool:
    """Return whether ``data`` is a config JSON or ``run_config.json`` rather than ADR 0011 settings.

    Those have ``run_config_version``, a ``mode`` or the shared sections at the top level; one
    without its version is refused by :func:`_from_config_file` with the reason.
    """
    if "settings_version" in data:
        return False
    return "run_config_version" in data or "mode" in data or any(name in data for name in SUB_TABLES)


def _from_config_file(data: Mapping, where: str | None) -> dict[str, Any]:
    """Return an old JSON config or ``run_config.json`` (``run_config_version`` 2) as settings.

    ``common`` keeps :class:`~cellpatcher.config.CommonConfig`'s keys, the shared sections move
    under it as sub-tables, and the mode sections stay. The record's other keys and its ``mode``
    are not settings and are left out; None values of off-by-default settings are dropped.
    """
    from cellpatcher.run_config_file import run_config_version

    run_config_version(data, where or "The config")
    common = dict(data.get(COMMON) or {})
    for name in SUB_TABLES:
        if name in data:
            common[name] = data[name]
    settings: dict[str, Any] = {"settings_version": _brick_settings.SETTINGS_VERSION, COMMON: common}
    for name in MODE_SECTIONS:
        if name in data:
            settings[name] = data[name]
    return _without_off_values(settings)
