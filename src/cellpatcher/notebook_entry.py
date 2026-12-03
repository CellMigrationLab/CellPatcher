"""The notebook card "Run on a validated folder" of CellPatcher (Spec ADR 0007; layer: ui).

preprocessing's one card renderer (``notebook_entry_card``), built from CellPatcher's declaration
of one patch mode (``common`` and that mode's section: the mode is the settings' selector, ADR 0011)
and calling :func:`cellpatcher.run_folder`.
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
        For another mode.
    """
    from morphobricks_preprocessing.notebook_entry_card import entry_card as card

    def run(folder: Path, output: Path, settings: Mapping, check: bool) -> object:
        given = {"settings_version": 1, **settings}
        given.setdefault(mode, {})  # the mode section names the mode, even with nothing set in it yet
        return run_folder(folder, output, settings=given, check=check)

    return card(declaration(mode), run, notebook_device=notebook_device)
