"""The ``run_config.json`` written beside ``patches.csv``, and reading it back (layer: orchestration).

Version 2 (CellPatcher v0.2.0, CP-2b; design v0.4 §6, §8) adds ``run_config_version`` and,
when a preprocessing run was read, a ``preprocessing`` section:

- ``run``: the run's output folder, as given (``common.preprocessing_run``, or the folder of
  ``normalization.plane_histograms`` for a CSV scope of ``run_patching``);
- ``manifest_sha256``: the SHA-256 of its ``run_manifest.json`` when this call opened it, which
  names the run's images, masks, roles and table exactly (a manifest changed since is refused
  when the file is written: :func:`cellpatcher.run_open.refuse_changed_manifest`);
- for a file run, ``layout``: the order of the arrays CellPatcher built from the roles
  the run recorded (T, Z, C, then Y, X; ``image`` and ``mask``), which delivers exported patches.
  Each image is read in its own roles (audit A-M1); when the images' layouts differ, ``image``
  and ``mask`` are the axes any of them has and ``images`` maps each image's path to its own
  ``image`` and ``mask`` layout (:func:`delivery_config` reads a patch's from there).

A file run also writes ``mask_conversions`` at the top level (Spec ADR 0005 BM2): the
resolver's ``Provenance.mask_conversions`` records, in its order, with no key added, renamed,
dropped or converted (``[{"mask_id": ..., "conversion": "connected_components", "connectivity": 8,
"labeller": "morphobricks_preprocessing.RunInputs.read_objects"}]``, or ``parent_labels_as_area``
with null ``connectivity`` and ``labeller``); ``[]`` when nothing was converted. It replaces
``cell.binary_mask_connectivity`` and ``preprocessing.mask_conversions``.

Every run writes ``code`` at the top level (issue #148): CellPatcher's own identity, by name, in the
form of preprocessing's records (``{"cellpatcher": code_identity(...)}``: ``distribution``,
``version``, ``verified``, ``record_sha256``, ``vcs_commit`` and ``reason``). ``vcs_commit`` is null
for an install that records no commit, and an unverified identity gives its ``reason``. No reader
needs it, so files without it are read as before, and the version stays 2.

A file run does not record ``common.image_axes``, ``mask_axes`` or the labels: they
are the run's, not settings (each patch's labels are in ``patches.csv``), so the file loads back
as a config a file run accepts. Config JSON files written before v0.10.0 carry the same version
(settings files are written by :func:`cellpatcher.settings.save_settings`; ``load_settings`` reads
both). Every reader refuses any other version, and a file without one.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

from cellpatcher.config import (
    RUN_CONFIG_VERSION as RUN_CONFIG_VERSION,
)
from cellpatcher.config import (
    CellPatcherConfig,
)
from cellpatcher.config import (
    config_from_dict as config_from_dict,
)
from cellpatcher.config import (
    delivery_config as delivery_config,
)
from cellpatcher.config import (
    run_config_version as run_config_version,
)
from cellpatcher.normalization import CSV_SCOPES, normalization_inputs, run_settings
from cellpatcher.run_open import refuse_changed_manifest
from cellpatcher.run_session import recalled, recalled_conversions, recalled_layouts

_DISTRIBUTION = "cellpatcher"
# The common settings a file run takes from the preprocessing run, not recorded.
_RUN_SETTINGS = ("image_axes", "mask_axes", "condition", "biological_repeat", "technical_repeat")


def run_config_data(config: CellPatcherConfig) -> dict:
    """Return the ``run_config.json`` content of a run with *config* (version 2).

    The config, ``run_config_version``, CellPatcher's own ``code`` identity, the ``preprocessing``
    section when a run was read and a file run's ``mask_conversions`` (see the module), and the
    normalization brick's records: ``normalization_inputs`` when a CSV is used,
    ``normalization_settings`` when normalization is on.

    Raises
    ------
    RuntimeError
        If the preprocessing run read was not opened in this call (an internal error: its
        manifest's SHA-256 is recorded when it is opened), or a file run's resolver record of
        ``mask_conversions`` was not kept in it (an internal error: never written as ``[]``).
    PreprocessingCheckError
        If the run's ``run_manifest.json`` changed since this call opened it.
    """
    data: dict[str, Any] = {"run_config_version": RUN_CONFIG_VERSION, **asdict(config)}
    preprocessing = _preprocessing_section(config)
    if preprocessing is not None:
        data["preprocessing"] = preprocessing
    if preprocessing is not None and "layout" in preprocessing:
        for name in _RUN_SETTINGS:
            data["common"].pop(name)
        # Spec ADR 0005 BM2: the resolver's records, copied as is (a file run always resolves, CP1). Missing
        # provenance is refused, never written as [] (v0.7.1, F3): only the resolver's empty record is [].
        records = recalled_conversions(config.common.preprocessing_run)
        if records is None:
            raise RuntimeError(
                f"The resolver's mask_conversions record of the preprocessing run {config.common.preprocessing_run} "
                "was not kept in this call, so run_config.json cannot record the run's mask conversions."
            )
        data["mask_conversions"] = [dict(record) for record in records]
    inputs = normalization_inputs(config)
    if inputs is not None:
        data["normalization_inputs"] = inputs
    settings = run_settings(config)
    if settings is not None:
        data["normalization_settings"] = settings
    data["code"] = {_DISTRIBUTION: _own_identity()}
    return data


def _own_identity() -> dict[str, object]:
    """Return CellPatcher's code identity (preprocessing's ``code_identity``), its version and commit in it.

    Code run from a source tree that was never installed has no version to read: every value is None
    and ``reason`` says so, as nothing is guessed and the run itself does not need it.
    """
    from morphobricks_preprocessing.code_identity import code_identity
    from morphobricks_preprocessing.lineage_schema import IDENTITY_KEYS

    try:
        return code_identity(_DISTRIBUTION)
    except metadata.PackageNotFoundError:
        known = {"distribution": _DISTRIBUTION, "verified": False, "reason": "not installed"}
        return {key: known.get(key) for key in IDENTITY_KEYS}


def write_run_config(path: Path, data: Mapping[str, Any]) -> None:
    """Write *data* (:func:`run_config_data`) as the ``run_config.json`` at *path*: the one writer of that file."""
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)


def _preprocessing_section(config: CellPatcherConfig) -> dict | None:
    """Return the ``preprocessing`` section: the run read, its manifest's SHA-256 and a file run's layout."""
    common, settings = config.common, config.normalization
    file_run = common.preprocessing_run is not None and recalled("file_run", common.preprocessing_run) is not None
    if file_run:
        run = common.preprocessing_run
    elif settings.enabled and settings.scope in CSV_SCOPES and settings.plane_histograms is not None:
        run = str(Path(settings.plane_histograms).expanduser().parent)
    else:
        return None
    sha256 = recalled("manifest_sha256", run)
    if sha256 is None:
        raise RuntimeError(f"The preprocessing run {run} was not opened in this call, so it cannot be recorded.")
    refuse_changed_manifest(run, sha256)
    section: dict[str, Any] = {"run": str(run), "manifest_sha256": sha256}
    if file_run:
        section["layout"] = {"image": common.image_axes, "mask": common.mask_axes}
        images = recalled_layouts(run) or {}
        if any(layout != section["layout"] for layout in images.values()):
            section["layout"]["images"] = images
    return section
