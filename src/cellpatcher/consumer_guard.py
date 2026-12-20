"""CellPatcher as a consumer of preprocessing runs: its manifest and its own guard (layer: io).

CellPatcher ships ``morphobricks_consumer.toml`` (package data, entry point group ``morphobricks.consumers``), so
that preprocessing refuses early, by name, a run CellPatcher cannot take (``describe --consumer cellpatcher`` and
the run's re-check). It declares ``volume_support = "none"`` (it patches 2-D plane images only, Spec ADR 0009,
Z-stack plan step Z6) and ``mixed_volume_support = false``; channels, RGB units and time points are allowed.

A manifest only narrows (ADR 0009); it never replaces the consumer's own guard. :func:`check_run` is that guard:
on every route that opens a run (:func:`cellpatcher.run_open.open_run`, hence every file run, the normalization
table, the notebook and the object scan; ``cellpatcher.entry``'s run-folder routes), before any pixel or mask is
read, any setting looked at and any earlier output reused, the whole run is checked against the rules of the same
file (``RunInputs.check_consumer``), whatever the run's ``consumer_check`` says. A run with a Z-stack is refused
with ``R_CONSUMER_DIMENSIONS_NOT_ALLOWED``, naming every offending image. The values are read from the file,
never repeated here, so the two cannot differ.
"""

from __future__ import annotations

import tomllib
from functools import cache
from importlib import resources
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from morphobricks_preprocessing.run_inputs import RunInputs

MANIFEST_FILE = "morphobricks_consumer.toml"
"""The consumer manifest's file name beside ``__init__.py`` (ADR 0009, CM1)."""
CONSUMER_ID = "cellpatcher"
"""The consumer ID: the manifest's ``consumer`` and the entry point's name."""


@cache
def manifest() -> MappingProxyType:
    """Return the shipped consumer manifest, as TOML (read once).

    Returns
    -------
    MappingProxyType
        The file's tables; ``["dimensions"]`` holds the rules.
    """
    text = resources.files("cellpatcher").joinpath(MANIFEST_FILE).read_text(encoding="utf-8")
    return MappingProxyType(tomllib.loads(text))


def dimensions() -> dict[str, Any]:
    """Return a copy of the manifest's ``[dimensions]`` rules."""
    return dict(manifest()["dimensions"])


def check_run(inputs: RunInputs) -> RunInputs:
    """Refuse a run that breaks what CellPatcher declares; return the run when it passes.

    Decided on the whole run from its recorded sizes; no pixel is read.

    Parameters
    ----------
    inputs
        The opened run.

    Returns
    -------
    RunInputs
        ``inputs``.

    Raises
    ------
    morphobricks_preprocessing.ConsumerDimensionsNotAllowedError
        ``R_CONSUMER_DIMENSIONS_NOT_ALLOWED`` (a ``ValueError``): a run with a Z-stack; the message names every
        offending image and the fix.
    """
    rules = dimensions()
    inputs.check_consumer(
        CONSUMER_ID,
        volume_support=rules["volume_support"],
        mixed_volume_support=rules["mixed_volume_support"],
        requires_calibration=rules["requires_calibration"],
    )
    return inputs
