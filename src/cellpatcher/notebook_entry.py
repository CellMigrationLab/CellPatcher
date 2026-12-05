"""The notebook card "Run on a validated folder" of CellPatcher (Spec ADR 0007; layer: ui).

preprocessing's one card renderer (``notebook_entry_card``), built from CellPatcher's declaration
of one patch mode (``common`` and that mode's section) and calling :func:`cellpatcher.run_folder`
with those settings and the mode.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from cellpatcher.entry import declaration, run_folder


def entry_card(mode: str, *, notebook_device: str | None = None) -> object:
    """Return the card for patch ``mode`` (``cell``, ``grid``, ``random`` or ``whole_fov``).

    Raises
    ------
    ValueError
        For another mode; when run, for a ``common.mode`` other than ``mode``.
    """
    from morphobricks_preprocessing.notebook_entry_card import entry_card as card

    def run(folder: Path, output: Path, settings: Mapping, check: bool) -> object:
        chosen = settings.get("common", {}).get("mode", mode)
        if chosen != mode:
            raise ValueError(f"This card patches in {mode} mode; common.mode {chosen!r} is another card's.")
        given = {**settings, "common": {**settings.get("common", {}), "mode": mode}}
        return run_folder(folder, output, settings=given, check=check)

    return card(declaration(mode), run, notebook_device=notebook_device)
