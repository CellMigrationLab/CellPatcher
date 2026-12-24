"""MorphoBricks brick settings, version 1 (ADR 0011): one way to read, edit, save and pass settings.

The **reference copy**: each brick vendors it byte for byte as ``src/<package>/_brick_settings.py``
and pins its git blob ID. Standard library only (Python 3.11+); it never imports a brick.

Two files, two shapes:

- **The defaults file** a brick ships: one table per setting, ``[<section>.<key>]``, with ``help``,
  ``unit`` (``""`` for text, switches and structured values, ``"1"`` for a dimensionless number)
  and, unless the setting is off by default, ``default``. ``common`` holds what requests share.
- **A settings file** a person edits: sections of ``key = value`` lines, at least those it changes.

This module checks the structure; the brick's own configuration object validates every value.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import stat
import tempfile
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

SETTINGS_VERSION = 1
COMMON = "common"
_ENTRY_KEYS = {"default", "unit", "help"}
SETTING_INVALID = "ENTRY_SETTING_INVALID"  # a --set item or replay that cannot be applied
REPLAY_VERSION = 1
REPLAY_RECORD = "settings_replay.json"  # in a replayed run's output: its parent and the overrides


class SettingsError(ValueError):
    """A defaults file or a settings file that does not follow ADR 0011; nothing is changed."""


class SetError(SettingsError):
    """``--set`` items or a replay refused (``ENTRY_SETTING_INVALID``); ``problems`` names each."""

    code = SETTING_INVALID

    def __init__(self, problems: Iterable[str]) -> None:
        self.problems = list(problems)
        super().__init__(f"{SETTING_INVALID}: " + "; ".join(self.problems))


@dataclass(frozen=True)
class Entry:
    """One declared setting: its default (``has_default`` False: off by default), unit and help."""

    default: object
    unit: str
    help: str
    has_default: bool


def _read(source: str | os.PathLike | Mapping) -> dict:
    """Return a mapping from a TOML or JSON file (by suffix) or a copy of a mapping."""
    if isinstance(source, Mapping):
        return copy.deepcopy(dict(source))
    path = Path(source)
    return _parse(path.read_bytes(), path)


def _parse(raw: bytes, path: Path) -> dict:
    """Return the mapping ``raw`` holds, read as TOML or JSON by ``path``'s suffix."""
    try:
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
    except (ValueError, tomllib.TOMLDecodeError) as exc:
        raise SettingsError(f"{path} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must hold a table at the top level")
    return data


def _version(data: Mapping, where: str) -> None:
    """Refuse a ``settings_version`` other than this module's (a missing one is version 1)."""
    version = data.get("settings_version", SETTINGS_VERSION)
    if version != SETTINGS_VERSION or isinstance(version, bool):
        raise SettingsError(f"{where}: settings_version {version!r} is not {SETTINGS_VERSION}")


def read_defaults(source: str | os.PathLike | Mapping) -> dict[str, dict[str, Entry]]:
    """Return ``{section: {key: Entry}}`` from a brick's defaults file.

    Refused: no ``common`` section, a setting that is no table or has other keys than ``default``,
    ``unit`` and ``help``, an empty ``help``, a ``unit`` that is no string.
    """
    data = _read(source)
    _version(data, "defaults")
    sections = {k: v for k, v in data.items() if k != "settings_version"}
    if COMMON not in sections:
        raise SettingsError("defaults: there is no [common] section")
    out: dict[str, dict[str, Entry]] = {}
    for section, table in sections.items():
        if not isinstance(table, dict):
            raise SettingsError(f"defaults: [{section}] is not a section")
        out[section] = {}
        for key, entry in table.items():
            where = f"defaults: {section}.{key}"
            if not isinstance(entry, dict):
                raise SettingsError(f"{where} must be a table with default, unit and help")
            extra = sorted(set(entry) - _ENTRY_KEYS)
            if extra:
                raise SettingsError(f"{where} has unknown keys {extra}")
            if not isinstance(entry.get("help"), str) or not entry["help"].strip():
                raise SettingsError(f"{where} needs a non-empty help")
            if not isinstance(entry.get("unit"), str):
                raise SettingsError(f'{where} needs a unit (a string; "" when none applies)')
            out[section][key] = Entry(
                entry.get("default"), entry["unit"], entry["help"], "default" in entry
            )
    return out


def default_settings(
    defaults: Mapping[str, Mapping[str, Entry]], sections: Iterable[str] | None = None
) -> dict:
    """Return the settings of ``common`` and ``sections`` (all when None) at their defaults.

    A setting off by default (no ``default``) is left out; a settings file may still set it.
    """
    wanted = list(defaults) if sections is None else [COMMON, *[s for s in sections if s != COMMON]]
    unknown = [s for s in wanted if s not in defaults]
    if unknown:
        raise SettingsError(f"unknown sections {unknown}; known: {sorted(defaults)}")
    out: dict = {"settings_version": SETTINGS_VERSION}
    for section in wanted:
        out[section] = {
            k: copy.deepcopy(e.default) for k, e in defaults[section].items() if e.has_default
        }
    return out


def _merge(base: object, override: object, default: object, where: str) -> object:
    """Return ``override`` merged onto ``base``: mappings key by key, anything else replaced.

    A ``default`` with keys refuses other keys; an empty one or none (a channel map) takes any.
    """
    if isinstance(base, dict) and isinstance(override, Mapping):
        merged, known = copy.deepcopy(base), default if isinstance(default, Mapping) else {}
        for key, value in override.items():
            if known and key not in {**known, **base}:
                held = sorted({**known, **base})
                raise SettingsError(f"{where}.{key} is not a known key; known: {held}")
            merged[key] = _merge(base.get(key), value, known.get(key), f"{where}.{key}")
        return merged
    return copy.deepcopy(override)


def load_settings(
    source: str | os.PathLike | Mapping,
    defaults: Mapping[str, Mapping[str, Entry]],
    sections: Iterable[str] | None = None,
) -> dict:
    """Return ``source`` (a settings file or a mapping) merged onto the defaults.

    The result holds ``common``, ``sections`` (all when None) and every section the source sets.
    An unknown section or key is refused by name.
    """
    data = _read(source)
    _version(data, "settings")
    given = [k for k in data if k != "settings_version"]
    wanted = list(dict.fromkeys([*(defaults if sections is None else sections), *given]))
    return update_settings(default_settings(defaults, wanted), data, defaults)


def update_settings(
    settings: Mapping, changes: Mapping, defaults: Mapping[str, Mapping[str, Entry]]
) -> dict:
    """Return ``settings`` with ``changes`` merged in (the "modify" step), leaving ``settings``.

    ``changes`` is shaped like a settings file and may name a section ``settings`` does not hold
    yet. An unknown section, key or nested key is refused by name, and nothing is changed.
    """
    _version(changes, "changes")
    out = copy.deepcopy(dict(settings))
    for section, table in changes.items():
        if section == "settings_version":
            continue
        if section not in defaults:
            raise SettingsError(f"unknown section {section!r}; known: {sorted(defaults)}")
        if not isinstance(table, Mapping):
            raise SettingsError(f"[{section}] must be a section of key = value lines")
        if out.get(section) is None:
            out[section] = default_settings(defaults, [section])[section]
        merged, known = dict(out[section]), defaults[section]
        out[section] = merged
        for key, value in table.items():
            if key not in known:
                raise SettingsError(f"{section}.{key} is not a setting; known: {sorted(known)}")
            merged[key] = _merge(merged.get(key), value, known[key].default, f"{section}.{key}")
    return out


def set_values(
    source: str | os.PathLike | Mapping, defaults: Mapping[str, Mapping[str, Entry]]
) -> dict:
    """Return only the values ``source`` sets, checked like :func:`load_settings`; no default added.

    What MorphoFeature passes (ADR 0011): a setting the source does not name stays absent.
    """
    data = _read(source)
    _version(data, "settings")
    empty = {section: {} for section in data if section != "settings_version"}
    return update_settings(empty, data, defaults)


def request_parameters(settings: Mapping, section: str | None = None) -> dict:
    """Return the flat parameters of one request: ``common`` overlaid with ``section``."""
    if section is not None and section not in settings:
        raise SettingsError(f"the settings have no section {section!r}")
    return copy.deepcopy({**settings.get(COMMON, {}), **(settings[section] if section else {})})


def _toml_value(value: object, where: str) -> str:
    """Return ``value`` as a TOML value (mappings as inline tables); refuse what TOML can't hold."""
    if isinstance(value, (bool, int, str)):
        return json.dumps(value, ensure_ascii=False)  # TOML writes these three as JSON does
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SettingsError(f"{where} = {value!r} cannot be written")
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v, where) for v in value) + "]"
    if isinstance(value, Mapping):
        items = [f"{_toml_key(k)} = {_toml_value(v, f'{where}.{k}')}" for k, v in value.items()]
        return "{" + ", ".join(items) + "}"
    if value is None:
        raise SettingsError(
            f"{where} is None: TOML has no null; save as .json, or leave the key out (the default)"
        )
    raise SettingsError(f"{where} = {value!r} ({type(value).__name__}) cannot be written to a file")


def _toml_key(key: object) -> str:
    """Return ``key`` bare when TOML allows it, else quoted."""
    text = str(key)
    if text and all(c.isascii() and (c.isalnum() or c in "-_") for c in text):
        return text
    return json.dumps(text, ensure_ascii=False)


def dumps(settings: Mapping) -> str:
    """Return ``settings`` as the text of a TOML settings file."""
    lines = [f"settings_version = {SETTINGS_VERSION}"]
    for section, table in settings.items():
        if section == "settings_version":
            continue
        lines += ["", f"[{_toml_key(section)}]"]
        lines += [f"{_toml_key(k)} = {_toml_value(v, f'{section}.{k}')}" for k, v in table.items()]
    return "\n".join(lines) + "\n"


def _plain(value: object) -> object:
    """Return ``value`` with tuples as lists and mappings as dicts (as a file reads them back)."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def save_settings(settings: Mapping, path: str | os.PathLike) -> Path:
    """Write ``settings`` whole (TOML, or JSON for a ``.json`` path), atomically; return the path.

    The text is read back before it replaces anything: what is written is what loads. Mode and
    failure as :func:`write_atomic`.
    """
    path = Path(path)
    expected = {"settings_version": SETTINGS_VERSION, **_plain(settings)}
    if path.suffix.lower() == ".json":
        try:
            text = json.dumps(expected, indent=2) + "\n"
        except TypeError as exc:
            raise SettingsError(f"the settings cannot be written: {exc}") from exc
        back = json.loads(text)
    else:
        text = dumps(settings)
        back = tomllib.loads(text)
    if back != expected:
        raise SettingsError("the settings do not read back as written; nothing was saved")
    return write_atomic(path, text)


def write_atomic(path: str | os.PathLike, data: str | bytes, *, sync: bool = False) -> Path:
    """Write ``data`` (text as UTF-8, written as given, or bytes) to ``path`` atomically.

    The one atomic writer of every brick (owner answer D3): a temporary file in the same folder
    replaces ``path``, so a reader sees the old file or the new one, never a part; on a failure the
    old file is left as it was and no temporary file remains. The file gets :func:`output_mode`.
    Where the system refuses to set a mode, the file is written all the same: on a disk with modes
    only its owner can read it then (0600), even if others could read the file it replaces; on a
    disk without modes the mount decides who can.
    ``sync`` flushes the file, and after the replace its folder: an error there leaves the new file.
    """
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    return write_via_temp(path, lambda temporary: temporary.write_bytes(raw), sync=sync)


def write_via_temp(
    path: str | os.PathLike, writer: Callable[[Path], object], *, sync: bool = False
) -> Path:
    """Call ``writer(temporary)``, then move the temporary file onto ``path`` atomically.

    For writers that take a path (Parquet, CSV, TIFF): the temporary file ends with ``path``'s
    suffix. Mode, failure and ``sync`` as :func:`write_atomic`.
    """
    path = Path(path)
    fd, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=f".tmp{path.suffix}"
    )
    os.close(fd)
    temporary = Path(name)
    try:
        writer(temporary)
        if os.name == "posix":
            try:
                mode = output_mode(path)
                os.chmod(temporary, mode)
            except OSError:  # vfat, exFAT and some network mounts refuse it: the content counts
                pass
        if sync:
            _fsync(temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    if sync and os.name == "posix":
        _fsync(path.parent)
    return path


def output_mode(target: str | os.PathLike) -> int:
    """Return the mode a file written to ``target`` gets (POSIX permission bits).

    An existing ``target`` keeps its mode; a new file gets 0666 less the umask, as from ``open()``.
    """
    try:
        return stat.S_IMODE(os.stat(target).st_mode)
    except OSError:  # no such file (or a link to none): a new file
        return 0o666 & ~_umask(Path(target).parent)


def _fsync(path: Path) -> None:
    """Flush ``path`` (a file, or a folder on POSIX) to disk."""
    fd = os.open(path, os.O_RDONLY if path.is_dir() else os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _umask(folder: Path) -> int:
    """Return the process's umask, reading it without ever changing it.

    Setting it would change it for every thread. Linux gives it in ``/proc``; elsewhere an empty
    file made for a moment in ``folder`` shows it (another disk may differ), else ``0o077``.
    """
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    try:
        with tempfile.TemporaryDirectory(dir=folder, prefix=".mode.") as probe:
            fd = os.open(Path(probe) / "mode", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
            try:
                return 0o666 & ~stat.S_IMODE(os.fstat(fd).st_mode)
            finally:
                os.close(fd)
    except OSError:
        return 0o077


def _split_item(item: str) -> tuple[str, list[str], str]:
    """Return a ``--set`` item's key text, key path and value text.

    They part at the first ``=`` after a whole TOML key: a quoted part of the key may hold ``=``.
    A line break in the key is refused: it could open a table.
    """
    text = item if isinstance(item, str) else ""
    for end in (i for i, char in enumerate(text) if char == "="):
        try:
            keys, path = tomllib.loads(f"{text[:end]} = 0"), []
        except tomllib.TOMLDecodeError:
            continue  # inside a quoted key, or no key at all: refused below
        while isinstance(keys, dict) and len(keys) == 1:
            path.append(next(iter(keys)))
            keys = keys[path[-1]]
        if keys == 0 and "\n" not in text[:end]:
            return text[:end], path, text[end + 1 :]
        break
    raise ValueError("is not SECTION.KEY=VALUE with a TOML dotted key")


def _set_item(item: str) -> tuple[tuple[str, ...], object]:
    """Return the key path and value of one ``--set`` item, read as strict TOML."""
    key_text, path, value_text = _split_item(item)
    if len(path) < 2:
        raise ValueError(f"{key_text.strip()!r} names no section: write SECTION.KEY")
    try:
        value = tomllib.loads(f"v = {value_text}")
        problem = "" if list(value) == ["v"] else "more than one value"
    except tomllib.TOMLDecodeError as exc:
        problem = str(exc)
    if problem:
        raise ValueError(
            f"{value_text.strip()!r} is not a TOML value ({problem}); quote text, as in "
            f"--set '{key_text.strip()}=\"{value_text.strip()}\"'"
        )
    _toml_value(value["v"], ".".join(path))  # a date, nan or inf: no settings file can hold it
    return tuple(path), value["v"]


def parse_set(items: Iterable[str]) -> dict:
    """Return the changes ``--set SECTION.KEY=VALUE`` items make, shaped like a settings file.

    The one ``--set`` parser (owner answer D1): each item is a TOML dotted key of at least two parts
    (deeper parts name nested keys), on one line, ``=`` and one TOML value, which may span lines
    where TOML allows it (an array). Text that is not TOML is refused, never taken as a string, and
    so is a value no settings file can hold (a date, ``nan``, ``inf``). One :class:`SetError` names
    every bad item, a key set twice, and a key set whole and in part.
    """
    changes: dict = {}
    problems, claimed = [], {}
    for item in items:
        try:
            path, value = _set_item(item)
        except ValueError as exc:
            problems.append(f"--set {item!r}: {exc}")
            continue
        clash = [s for p, s in claimed.items() if p[: len(path)] == path[: len(p)]]
        if clash:
            problems.append(f"--set {item!r}: {'.'.join(path)} is also set by {clash[0]!r}")
            continue
        claimed[path] = item
        table = changes
        for key in path[:-1]:
            table = table.setdefault(key, {})
        table[path[-1]] = value
    if problems:
        raise SetError(problems)
    return changes


def apply_set(
    settings: Mapping, items: Iterable[str], defaults: Mapping[str, Mapping[str, Entry]]
) -> dict:
    """Return ``settings`` with the ``--set`` items on top, leaving ``settings`` and every file.

    An unknown section or key is a :class:`SetError` too, as every ``--set`` refusal.
    """
    changes = parse_set(items)
    try:
        return update_settings(settings, changes, defaults)
    except SettingsError as exc:
        raise SetError([str(exc)]) from exc


@dataclass(frozen=True)
class Replay:
    """A run replayed with ``--set``: the settings to run and what :func:`write_replay` records."""

    settings: dict
    parent: Path
    record: Path
    output: Path
    text: str


def replay_settings(
    parent: str | os.PathLike,
    output: str | os.PathLike,
    items: Iterable[str],
    defaults: Mapping[str, Mapping[str, Entry]],
    *,
    record: str = "settings_used",
) -> Replay:
    """Return the parent run's checked settings with the ``--set`` items on top, for a new folder.

    The ``--set`` policy (owner answer iu-S2): the overrides go on the record the parent run wrote,
    ``<parent>/<record>.toml`` (else ``.json``), checked against the defaults; nothing in ``parent``
    is written. A setting with a default that neither the record nor the overrides hold is refused,
    never given today's default; a key inside a setting that is a table is not, as it may not apply
    (``percentiles`` with ``method = "minmax"``). When both record files exist they must agree, in
    the type of each value too. The brick checks that ``parent`` is a complete run.
    """
    parent, output, items = Path(parent).absolute(), Path(output).absolute(), list(items)
    found = [p for s in (".toml", ".json") if (p := parent / f"{record}{s}").is_file()]
    if not found:
        raise SetError([f"{parent} holds no {record}.toml or .json: --set replays a run's record"])
    if output.exists() or output.is_symlink():
        raise SetError([f"{output} exists: a replay writes a new output folder, never over a run"])
    if output.resolve().is_relative_to(parent.resolve()):
        raise SetError([f"{output} is inside the parent run {parent}, which a replay never writes"])
    try:
        raw = [path.read_bytes() for path in found]  # read once: the digest is of what was read
        recorded = [
            {"settings_version": SETTINGS_VERSION, **_parse(data, path)}
            for data, path in zip(raw, found, strict=True)
        ]
        checked = load_settings(recorded[0], defaults, [])
    except (SettingsError, OSError) as exc:
        raise SetError([f"the parent run's record {found[0]}: {exc}"]) from exc
    if len({json.dumps(r, sort_keys=True, default=repr) for r in recorded}) > 1:  # false is not 0
        raise SetError([f"{parent}: {found[0].name} and {found[1].name} hold different settings"])
    settings = apply_set(checked, items, defaults)
    changes = parse_set(items)
    given = [{COMMON: {}}, recorded[0], changes]  # [common] is always there, as when loaded
    base = default_settings(defaults, [s for s in settings if s != "settings_version"])
    del base["settings_version"]
    keys = [(section, key) for section, table in base.items() for key in table]
    missing = [f"{s}.{k}" for s, k in keys if not any(k in held.get(s, {}) for held in given)]
    if missing:
        problem = f"the parent run's record {found[0]} does not hold {', '.join(missing)}"
        raise SetError([f"{problem}; a replay takes no default: give the value with --set"])
    data = {
        "replay_version": REPLAY_VERSION,
        "parent_run": str(parent),
        "parent_record": found[0].name,
        "parent_record_sha256": hashlib.sha256(raw[0]).hexdigest(),
        "overrides": items,
        "changes": _plain(changes),
    }
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return Replay(_as_given(settings, given), parent, found[0], output, text)


def _as_given(settings: Mapping, given: Iterable[Mapping]) -> dict:
    """Return ``settings`` with only the keys, nested ones included, that ``given`` holds."""
    out = {}
    for key, value in settings.items():
        held = [mapping[key] for mapping in given if key in mapping]
        if held and isinstance(value, Mapping):
            out[key] = _as_given(value, [v for v in held if isinstance(v, Mapping)])
        elif held:
            out[key] = value
    return out


def write_replay(replay: Replay) -> Path:
    """Write ``<output>/settings_replay.json`` (the parent run and the overrides); return it.

    The brick makes the output folder first, with ``mkdir(exist_ok=False)``, and stops when that
    fails: this function cannot tell that folder from one somebody else made since the check. An
    existing record is refused, and so is an ``output`` that is no folder, a link, or in the parent.
    """
    output = replay.output
    inside = output.resolve().is_relative_to(replay.parent.resolve())
    if output.is_symlink() or not output.is_dir() or inside:
        raise SetError([f"{output} is not the new output folder of this replay: make it first"])
    target = output / REPLAY_RECORD
    try:
        with open(target, "x", encoding="utf-8", newline="\n") as record:  # refuses a link too
            record.write(replay.text)
    except FileExistsError as exc:
        problem = f"{target} exists: a replay record is never written over a run"
        raise SetError([problem]) from exc
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target


__all__ = [
    "COMMON",
    "REPLAY_RECORD",
    "REPLAY_VERSION",
    "SETTINGS_VERSION",
    "SETTING_INVALID",
    "Entry",
    "Replay",
    "SetError",
    "SettingsError",
    "apply_set",
    "default_settings",
    "dumps",
    "load_settings",
    "output_mode",
    "parse_set",
    "read_defaults",
    "replay_settings",
    "request_parameters",
    "save_settings",
    "set_values",
    "update_settings",
    "write_atomic",
    "write_replay",
    "write_via_temp",
]
