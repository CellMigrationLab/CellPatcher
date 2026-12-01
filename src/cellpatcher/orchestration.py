from __future__ import annotations

import json
import os
import warnings
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

from cellpatcher import _brick_settings
from cellpatcher.config import CellPatcherConfig
from cellpatcher.fractions import check_choice
from cellpatcher.setting_checks import MODES
from cellpatcher.settings import (
    COMMON,
    MODE_SECTIONS,
    SUB_TABLES,
    config_from_settings,
    default_settings,
    load_settings,
    save_settings,
    settings_from_config,
    update_settings,
)
from cellpatcher.file_runs import FileRun, leaves, masks_used, open_file_run, patch_fovs, run_config_for
from cellpatcher.io import SINGLE_TECHNICAL_REPEAT_LABEL, ConditionRepeatFolder
from cellpatcher.export import IMAGE_TABLE_FILENAME, save_image_table_csv, save_metadata_csv
from cellpatcher.positions import POSITION_TABLE_FILENAME, save_position_table_csv
from cellpatcher.pipeline import RUN_CONFIG_FILENAME, PatchingResult
from cellpatcher.run_config_file import config_from_dict, run_config_data
from cellpatcher.run_session import statistics_session

_REMOVED_IN = "v0.11.0"
"""The release that removes the deprecated JSON config functions (deprecated in v0.10.0, Spec ADR 0011)."""


def _deprecated(old: str, new: str) -> None:
    """Warn that ``old`` is deprecated and removed in :data:`_REMOVED_IN`, naming ``new``."""
    warnings.warn(
        f"{old} is deprecated and will be removed in CellPatcher {_REMOVED_IN}; use {new} "
        "(cellpatcher.settings, MorphoBricks-Spec ADR 0011). Config files written before stay readable "
        "by cellpatcher.settings.load_settings().",
        DeprecationWarning,
        stacklevel=3,
    )


def apply_overrides(config: CellPatcherConfig, overrides: dict[str, Any]) -> CellPatcherConfig:
    """Return a copy of *config* with dotted-path *overrides* applied.

    .. deprecated:: 0.10.0
        Removed in v0.11.0. Use :func:`cellpatcher.settings.update_settings` on
        :func:`cellpatcher.settings.settings_from_config`, then
        :func:`cellpatcher.settings.config_from_settings`, or set attributes on a copy.

    Each key in *overrides* is ``"mode"``, a top-level section of ``CellPatcherConfig``
    (``"grid"``, with a mapping or a section dataclass) or ``"<section>.<field>"``
    (``"grid.tile_size"``). The changes are merged with :func:`cellpatcher.settings.update_settings`,
    so every value is checked at once.

    Raises
    ------
    ValueError
        If a key refers to an unknown section or field, or a value the config refuses.
    """
    _deprecated("apply_overrides()", "update_settings(settings_from_config(config), changes)")
    return _apply_overrides(config, overrides)


def _apply_overrides(config: CellPatcherConfig, overrides: Mapping[str, Any]) -> CellPatcherConfig:
    """Return a copy of *config* with dotted-path *overrides*, merged by ``settings.update_settings``."""
    known = [section.name for section in fields(CellPatcherConfig)]
    mode, changes = config.mode, {}
    for key, value in overrides.items():
        section, _, name = key.partition(".")
        if not name and key == "mode":
            mode = value
            continue
        if section not in known:
            what = "config section" if name else "top-level config field"
            raise ValueError(f"Unknown {what}: '{section}'. Valid {'sections' if name else 'fields'}: {known}.")
        if name:
            if name not in getattr(getattr(config, section), "__dataclass_fields__", {}):
                raise ValueError(f"Unknown field '{name}' in config section '{section}'.")
            value = {name: value}
        elif is_dataclass(value):
            value = asdict(value)
        _settings_place(changes, section).update(value)
    check_choice(mode, MODES, "mode")
    settings = update_settings(settings_from_config(config), changes)
    return config_from_settings(settings, mode)


def _settings_place(changes: dict, section: str) -> dict:
    """Return the mapping of *changes* a config section's fields go to (``common``, a sub-table or a mode)."""
    if section == COMMON:
        return changes.setdefault(COMMON, {})
    if section in SUB_TABLES:
        return changes.setdefault(COMMON, {}).setdefault(section, {})
    return changes.setdefault(section, {})


def default_config() -> CellPatcherConfig:
    """Return a fresh default :class:`~cellpatcher.CellPatcherConfig` instance.

    This is the recommended starting point for building a config in code.
    Attributes can be edited directly on the returned object — you get IDE
    autocomplete and validation fires immediately::

        from cellpatcher import default_config, run_patching_pipeline

        cfg = default_config()          # mode='cell', all defaults
        cfg.mode = "grid"
        cfg.grid.tile_size = 64
        cfg.grid.overlap = 0.1
        cfg.common.output_dir = "./patches"
        cfg.export.enabled = True

        result = run_patching_pipeline("./images", config=cfg)

    Returns
    -------
    CellPatcherConfig
        A new config with all fields set to their defaults.
    """
    return CellPatcherConfig()


def save_default_config(path: str | os.PathLike) -> Path:
    """Write the default settings of every mode to *path* (TOML, or JSON for a ``.json`` path).

    .. deprecated:: 0.10.0
        Removed in v0.11.0. Use ``save_settings(default_settings(), path)`` of
        :mod:`cellpatcher.settings`, which this calls. The file is a settings file (ADR 0011), no
        longer the former config JSON; :func:`load_config` and
        :func:`cellpatcher.settings.load_settings` read both.

    Returns
    -------
    Path
        The path written.
    """
    _deprecated("save_default_config()", "save_settings(default_settings(), path)")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return save_settings(default_settings(), out)


def save_config_for_mode(mode: str, path: str | os.PathLike) -> Path:
    """Write the default settings of *mode* (``common`` and its section) to *path*.

    .. deprecated:: 0.10.0
        Removed in v0.11.0. Use ``save_settings(default_settings(mode), path)`` of
        :mod:`cellpatcher.settings`, which this calls. :func:`load_config` reads the file back
        as a config of *mode* (its one mode section).

    Raises
    ------
    ValueError
        For a mode other than ``'cell'``, ``'random'``, ``'grid'`` or ``'whole_fov'``.
    """
    _deprecated("save_config_for_mode()", "save_settings(default_settings(mode), path)")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}.")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return save_settings(default_settings(mode), out)


def load_config(path: str | os.PathLike) -> CellPatcherConfig:
    """Load a :class:`~cellpatcher.CellPatcherConfig` from a settings file, an old config JSON or a ``run_config.json``.

    .. deprecated:: 0.10.0
        Removed in v0.11.0. Use ``config_from_settings(load_settings(path), mode)`` of
        :mod:`cellpatcher.settings`; ``load_settings`` reads every file this reads, forever.

    A file with ``run_config_version`` (a config JSON written before v0.10.0, or a run's
    ``run_config.json``) is read as before, with its ``mode``. A settings file (ADR 0011) has no
    mode: the config's mode is the one mode section the file holds (as
    :func:`save_config_for_mode` writes it), else ``"cell"``.
    """
    _deprecated("load_config()", "config_from_settings(load_settings(path), mode)")
    data = _brick_settings._read(path)
    if "run_config_version" in data:
        return config_from_dict(data, str(path))
    modes = [section for section in data if section in MODE_SECTIONS]
    return config_from_settings(load_settings(data), modes[0] if len(modes) == 1 else "cell")


def run_patching_pipeline(
    image_folder_path: str | os.PathLike,
    *,
    config: CellPatcherConfig | None = None,
    mask_folder_path: str | os.PathLike | None = None,
    overrides: dict[str, Any] | None = None,
) -> PatchingResult:
    """Patch the images of a clean preprocessing run of one condition and biological repeat.

    The run is ``config.common.preprocessing_run`` (its output folder), opened
    with ``RunInputs.open`` with *image_folder_path* as the experiment root
    (:mod:`cellpatcher.file_runs`, design v0.4 §6): the images patched are the
    run's, read with the roles it recorded, with their labels and
    ``position_id`` as it recorded them, and their masks are those it paired.
    Without a run, a ``PreprocessingCheckError`` (``no_preprocessing_run``)
    gives the preprocessing command. A run with several conditions or
    biological repeats is refused: use :func:`run_patching_condition_repeat_tree`.

    **Typical usage — direct attribute editing (recommended for interactive use)**

    Build a config, set attributes, and pass it in.  This gives you IDE
    autocomplete and immediate validation::

        from cellpatcher import CellPatcherConfig, run_patching_pipeline

        cfg = CellPatcherConfig(mode="grid")
        cfg.common.preprocessing_run = "./images_MorphoBricks_Preprocessing"
        cfg.grid.tile_size = 64
        cfg.grid.overlap = 0.1
        cfg.common.output_dir = "./patches"
        cfg.export.enabled = True

        result = run_patching_pipeline("./images", config=cfg)

    For cell mode you also need to supply a mask folder::

        cfg = CellPatcherConfig(mode="cell")
        cfg.cell.patch_size = 128
        cfg.common.output_dir = "./cell_patches"
        cfg.export.enabled = True

        result = run_patching_pipeline(
            "./images",
            mask_folder_path="./masks",
            config=cfg,
        )

    **Settings files — load, modify, run** (:mod:`cellpatcher.settings`, Spec ADR 0011)::

        from cellpatcher import run_patching_pipeline
        from cellpatcher import settings as cp_settings

        base = cp_settings.load_settings("cellpatcher.toml", mode="grid")
        for tile_size in [64, 128, 256]:
            settings = cp_settings.update_settings(
                base, {"grid": {"tile_size": tile_size}, "common": {"output_dir": f"./patches_{tile_size}"}}
            )
            run_patching_pipeline("./images", config=cp_settings.config_from_settings(settings, "grid"))

    The *overrides* keyword is an inline shorthand for a copy of *config* with dotted-path
    changes::

        run_patching_pipeline(
            "./images",
            config=base,
            overrides={"grid.tile_size": 64, "common.output_dir": "./patches_64"},
        )

    Parameters
    ----------
    image_folder_path:
        The experiment root: where the preprocessed experiment is now (it
        may have been moved or copied since the run; its images must be
        unchanged).
    config:
        A :class:`~cellpatcher.CellPatcherConfig` instance.  Defaults to
        ``CellPatcherConfig()`` (cell mode with all defaults).
    mask_folder_path:
        Where the run's masks folder is now; None: where the run recorded
        it. The masks are those the run paired (masks-folder TIFFs and
        OME-Zarr label images), of the type ``config.matching.mask_type``
        (None: the run's only type).

        * ``'cell'`` mode always reads masks.
        * ``'random'`` mode reads them when this or ``matching.mask_type``
          is given — masks restrict where patches are sampled.
        * ``'grid'`` and ``'whole_fov'`` read none; given, it only says
          where the run's masks folder is now (its masks are checked there,
          as for the tree run).
    overrides:
        Optional dotted-path overrides applied on top of *config* before
        running: ``"mode"`` or ``"<section>.<field>"``, merged with
        :func:`cellpatcher.settings.update_settings` (every value checked).
        The original *config* object is not mutated.  Example::

            overrides={"grid.tile_size": 64, "common.output_dir": "./out"}

    Returns
    -------
    PatchingResult
        Regions, optional patch arrays, and exported file paths. Each
        patch's ``source_relative_path`` is its image's path relative to the
        experiment root, as the run recorded it.

    Raises
    ------
    PreprocessingCheckError
        Without ``common.preprocessing_run``, or when ``RunInputs`` refuses
        the run (an image or mask changed or missing, a run before v0.4).
    ValueError
        For ``common.image_axes``/``mask_axes`` other than ``"YX"``, labels
        other than ``"single"``, or ``normalization.experiment_root``/``masks_root``:
        file runs read these from the run and its arguments (the message says so).
    """
    config = _checked_config(config, overrides)
    with statistics_session():
        # grid/whole_fov read no masks: a masks folder given for them only says where the run's is now.
        use_masks = masks_used(config, mask_folder_path)
        run = open_file_run(
            config, image_folder_path, mask_folder_path, use_masks=use_masks, where="run_patching_pipeline"
        )
        groups = leaves(run)
        labels = {(leaf.condition, leaf.biological_repeat) for leaf, _ in groups}
        if len(labels) > 1:
            raise ValueError(
                f"The preprocessing run has {len(labels)} conditions or biological repeats; "
                "run_patching_pipeline patches one. Use run_patching_condition_repeat_tree for the whole "
                "experiment."
            )
        ((condition, biological_repeat),) = labels
        leaf_config = run_config_for(config, run, (condition, biological_repeat, SINGLE_TECHNICAL_REPEAT_LABEL))
        return patch_fovs(run, run.fovs, leaf_config)


def _checked_config(config: CellPatcherConfig | None, overrides: dict[str, Any] | None) -> CellPatcherConfig:
    """Return *config* (default: ``CellPatcherConfig()``) with *overrides* applied."""
    if config is None:
        config = CellPatcherConfig()
    if not isinstance(config, CellPatcherConfig):
        raise TypeError("config must be a CellPatcherConfig instance.")
    return _apply_overrides(config, overrides) if overrides else config


@dataclass
class ConditionRepeatResult:
    """One leaf's outcome from :func:`run_patching_condition_repeat_tree`.

    ``technical_repeat`` is the leaf's technical-repeat folder (a well, a
    dish), or ``SINGLE_TECHNICAL_REPEAT_LABEL`` when the biological-repeat
    folder held its images directly; ``relative_folder`` is where its outputs
    go under ``output_dir``.
    """
    condition: str
    biological_repeat: str
    image_folder: str
    result: PatchingResult
    technical_repeat: str = SINGLE_TECHNICAL_REPEAT_LABEL
    relative_folder: str = ""


def run_patching_condition_repeat_tree(
    image_root_path: str | os.PathLike,
    *,
    config: CellPatcherConfig | None = None,
    mask_root_path: str | os.PathLike | None = None,
    overrides: dict[str, Any] | None = None,
    combine_metadata: bool = False,
    progress_callback: Callable[[int, int, ConditionRepeatFolder | None], object] | None = None,
) -> list[ConditionRepeatResult]:
    """Patch every image of a clean preprocessing run, one leaf per
    ``<condition>/<biological_repeat>[/<technical_repeat>]``.

    (The function keeps its historical ``condition_repeat`` name; the
    folder level it reads below each condition is the biological repeat.)

    The run is ``config.common.preprocessing_run``, opened with
    ``RunInputs.open`` with *image_root_path* as the experiment root and
    *mask_root_path* as its masks folder (:mod:`cellpatcher.file_runs`,
    design v0.4 §6). Its images are grouped by the labels the run recorded
    for them (``"single"`` for a level an experiment does not have, as the
    preprocessing brick names it), read with the roles it recorded, and
    their masks are those it paired; no name is parsed and no axis is
    given. Without a run, a ``PreprocessingCheckError``
    (``no_preprocessing_run``) gives the preprocessing command.

    Each leaf gets a copy of *config* with its labels. When
    ``config.export.enabled`` and ``config.common.output_dir`` are set, each
    leaf's ``output_dir`` becomes ``<output_dir>/<condition>/<biological_repeat>``,
    or ``<output_dir>/<condition>/<biological_repeat>/<technical_repeat>`` for a
    technical repeat other than ``"single"``, mirroring the input layout. ``image_id``
    restarts at ``image_0000`` in every leaf; ``patch_id`` starts with the
    image's FOV key (``<condition>/<biological_repeat>/<technical_repeat>/<position_id>``,
    D85), so it is unique across the whole tree.

    Parameters
    ----------
    image_root_path:
        The experiment root: where the preprocessed experiment is now (it
        may have been moved or copied since the run; its images must be
        unchanged).
    config:
        Base :class:`~cellpatcher.CellPatcherConfig`, applied to every leaf
        (with the labels and ``.output_dir`` set per leaf as described
        above). Defaults to ``CellPatcherConfig()``.
    mask_root_path:
        Where the run's masks folder is now; None: where the run recorded
        it. ``mode='cell'`` reads the masks of type
        ``config.matching.mask_type`` (None: the run's only type);
        ``mode='random'`` reads them when this or ``matching.mask_type`` is
        given, and every image must then have one; ``'grid'``/``'whole_fov'``
        read none.
    overrides:
        Same as :func:`run_patching_pipeline`, applied to every leaf. The
        removed matching options are refused by name, as there.
    combine_metadata:
        When ``True`` (requires ``config.export.enabled`` and
        ``config.common.output_dir``), a single ``patches.csv``, a single
        ``images.csv`` (every image of every leaf) and a single
        ``run_config.json`` are written directly in ``output_dir`` instead
        of one set per leaf folder. The patch files themselves still go to
        each leaf's ``<output_dir>/<condition>/<biological_repeat>[/<technical_repeat>]/``,
        and each row's ``patch_file`` is that file's path relative to
        ``output_dir`` (e.g.
        ``"treated/2026_01_01/treated_2026_01_01_single_img_grid-y0-x0-h128-w128.tif"``,
        or ``"treated/2026_01_01/B02/treated_2026_01_01_B02_img_grid-y0-x0-h128-w128.tif"``), so it
        stays relative to the CSV exactly as in the per-leaf layout. Every
        leaf's ``result.metadata_file`` (and ``result.image_table_file``)
        then points to the combined CSV.
    progress_callback:
        Optional ``callable(completed, total, leaf)``, called before each
        leaf is processed (``leaf`` is the
        :class:`~cellpatcher.io.ConditionRepeatFolder` about to run) and
        once more at the end with ``completed == total`` and ``leaf=None``.

    Returns
    -------
    list[ConditionRepeatResult]
        One entry per leaf: conditions, then biological repeats, then
        technical repeats, each sorted by name.

    Raises
    ------
    PreprocessingCheckError, ValueError
        As :func:`run_patching_pipeline`, before any image is read. A
        failing leaf aborts the whole run rather than being skipped.
    """
    config = _checked_config(config, overrides)
    if combine_metadata and (not config.export.enabled or config.common.output_dir is None):
        raise ValueError(
            "combine_metadata=True requires config.export.enabled=True and config.common.output_dir to be set."
        )
    use_masks = masks_used(config, mask_root_path)
    with statistics_session():
        run = open_file_run(
            config, image_root_path, mask_root_path, use_masks=use_masks, where="run_patching_condition_repeat_tree"
        )
        groups = leaves(run)
        results = _patch_leaves(config, run, groups, combine_metadata, progress_callback)
        if combine_metadata:  # in the session: its normalization_inputs come from the run opened above
            tree_config = run_config_for(config, run, (SINGLE_TECHNICAL_REPEAT_LABEL,) * 3)
            _write_combined_metadata(tree_config, Path(config.common.output_dir), results)
    if progress_callback is not None:
        progress_callback(len(groups), len(groups), None)
    return results


def _patch_leaves(
    config: CellPatcherConfig,
    run: FileRun,
    groups: list[tuple[ConditionRepeatFolder, list]],
    combine_metadata: bool,
    progress_callback: Callable | None,
) -> list[ConditionRepeatResult]:
    """Patch each leaf of a tree run with its own labels and output folder.

    Every leaf gets the base settings, its labels from the run, and, with
    ``common.output_dir``, ``<output_dir>/<condition>/<biological_repeat>[/<technical_repeat>]``.
    With combined metadata the per-leaf CSV and run config are replaced by one
    pair written in ``output_dir`` after all leaves have run.
    """
    base_output_dir = Path(config.common.output_dir) if config.common.output_dir is not None else None
    leaf_export = (
        replace(config.export, save_metadata_csv=False, save_run_config=False) if combine_metadata else config.export
    )
    results: list[ConditionRepeatResult] = []
    for index, (leaf, fovs) in enumerate(groups):
        if progress_callback is not None:
            progress_callback(index, len(groups), leaf)
        leaf_config = run_config_for(config, run, (leaf.condition, leaf.biological_repeat, leaf.technical_repeat))
        if base_output_dir is not None:
            leaf_config.common.output_dir = str(base_output_dir / leaf.relative_folder)
        result = patch_fovs(run, fovs, replace(leaf_config, export=leaf_export))
        results.append(
            ConditionRepeatResult(
                condition=leaf.condition,
                biological_repeat=leaf.biological_repeat,
                image_folder=str(leaf.image_folder),
                result=result,
                technical_repeat=leaf.technical_repeat,
                relative_folder=leaf.relative_folder.as_posix(),
            )
        )
    return results


def _write_combined_metadata(config: CellPatcherConfig, output_dir: Path, results: list[ConditionRepeatResult]) -> None:
    """Write one run_config.json, one patches.csv and one images.csv covering every leaf of a tree run."""
    data = run_config_data(config)  # before the file is created: a refusal leaves none
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / RUN_CONFIG_FILENAME).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

    all_patches = []
    for leaf_result in results:
        for patch in leaf_result.result.patches:
            # Leaf patch files live in
            # <output_dir>/<condition>/<biological_repeat>[/<technical_repeat>]/,
            # so prefix that folder to keep patch_file relative to the CSV.
            if patch.patch_file:
                patch.patch_file = (Path(leaf_result.relative_folder) / patch.patch_file).as_posix()
            patch.config_file = RUN_CONFIG_FILENAME
        all_patches.extend(leaf_result.result.patches)

    if config.export.save_metadata_csv:
        csv_path = output_dir / "patches.csv"
        save_metadata_csv(all_patches, csv_path)
        # Every image of every leaf, with those that gave no patch.
        image_table_path = output_dir / IMAGE_TABLE_FILENAME
        records = [record for leaf_result in results for record in leaf_result.result.image_records]
        save_image_table_csv(records, image_table_path)
        save_position_table_csv(records, output_dir / POSITION_TABLE_FILENAME)  # every position of every leaf
        for leaf_result in results:
            leaf_result.result.metadata_file = str(csv_path)
            leaf_result.result.image_table_file = str(image_table_path)
            leaf_result.result.position_table_file = str(output_dir / POSITION_TABLE_FILENAME)
