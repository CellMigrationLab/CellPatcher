"""Patch every image of a preprocessing run: the one file run every route ends in (layer: orchestration).

:func:`cellpatcher.run_folder` (the command line's and the notebook's route) calls :func:`patch_run`
with the config its settings make; tests call it with a config to see the patches in memory. There
is no other file run.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from cellpatcher.config import CellPatcherConfig
from cellpatcher.export import IMAGE_TABLE_FILENAME, save_image_table_csv, save_metadata_csv
from cellpatcher.extract import reaches_over_edge
from cellpatcher.file_runs import leaves, open_file_run, patch_fovs, run_config_for
from cellpatcher.io import SINGLE_TECHNICAL_REPEAT_LABEL, ConditionRepeatFolder
from cellpatcher.pipeline import RUN_CONFIG_FILENAME, PatchingResult
from cellpatcher.positions import POSITION_TABLE_FILENAME, save_position_table_csv
from cellpatcher.run_config_file import run_config_data, write_run_config
from cellpatcher.run_request import masks_used
from cellpatcher.run_session import statistics_session
from cellpatcher.types import PatchRegion

Progress = Callable[[int, int, ConditionRepeatFolder | None], object]
"""``progress(completed, total, leaf)``: before each leaf, and once at the end with ``leaf=None``."""


def patch_run(
    experiment_root: str | os.PathLike,
    *,
    config: CellPatcherConfig | None = None,
    masks_root: str | os.PathLike | None = None,
    progress: Progress | None = None,
) -> PatchingResult:
    """Patch every image of the clean preprocessing run ``config.common.preprocessing_run``.

    The run is opened with ``RunInputs.open`` with *experiment_root* and *masks_root* (where the
    experiment and its masks folder are now; None: where the run recorded the masks), design v0.4
    §6. Its images are read with the roles it recorded, with its labels and ``position_id``, and
    their masks are those it paired, of the type ``config.matching.mask_type`` (None: the run's
    only type in ``cell`` mode). ``cell`` mode reads masks; ``random`` mode when ``matching.mask_type`` is set or
    ``random.min_mask_fraction`` is above 0, else it samples the whole image; ``grid`` and ``whole_fov`` read none.

    The images are patched leaf by leaf (``<condition>/<biological_repeat>[/<technical_repeat>]``,
    sorted by those labels; ``image_id`` restarts in each leaf, ``patch_id`` starts with the FOV
    key). With ``config.export.enabled`` and ``common.output_dir``, each leaf's patch files go to
    ``<output_dir>/<leaf folder>/``, and one ``patches.csv`` (``patch_file`` relative to it),
    ``images.csv``, ``positions.csv`` and ``run_config.json`` cover every leaf in ``output_dir``.

    Returns
    -------
    PatchingResult
        Every leaf's patches, arrays, exported files and image records, in leaf order.

    Raises
    ------
    PreprocessingCheckError
        Without ``common.preprocessing_run``, or when ``RunInputs`` refuses the run.
    ValueError
        For ``common.image_axes``/``mask_axes`` other than ``"YX"``, labels other than ``"single"``,
        ``normalization.experiment_root``/``masks_root`` (file runs read these from the run and its
        arguments), or export without ``common.output_dir``. A failing image stops the run.
    """
    config = CellPatcherConfig() if config is None else config
    if not isinstance(config, CellPatcherConfig):
        raise TypeError("config must be a CellPatcherConfig instance.")
    output_dir = None if config.common.output_dir is None else Path(config.common.output_dir)
    if config.export.enabled and output_dir is None:
        raise ValueError("export.enabled=True requires common.output_dir.")
    leaf_export = replace(config.export, save_metadata_csv=False, save_run_config=False)
    with statistics_session():
        run = open_file_run(
            config, experiment_root, masks_root, use_masks=masks_used(config), where="patch_run"
        )
        groups = leaves(run)
        combined = PatchingResult(patches=[], patch_arrays=None)
        for index, (leaf, fovs) in enumerate(groups):
            if progress is not None:
                progress(index, len(groups), leaf)
            leaf_config = run_config_for(config, run, (leaf.condition, leaf.biological_repeat, leaf.technical_repeat))
            if output_dir is not None:
                leaf_config.common.output_dir = str(output_dir / leaf.relative_folder)
            result = patch_fovs(run, fovs, replace(leaf_config, export=leaf_export))
            _add(combined, result, leaf.relative_folder.as_posix() if config.export.enabled else None, config)
        if config.export.enabled:  # in the session: its normalization_inputs come from the run opened above
            _write_tables(run_config_for(config, run, (SINGLE_TECHNICAL_REPEAT_LABEL,) * 3), output_dir, combined)
    if progress is not None:
        progress(len(groups), len(groups), None)
    return combined


def _add(combined: PatchingResult, result: PatchingResult, folder: str | None, config: CellPatcherConfig) -> None:
    """Append a leaf's result; with export, each ``patch_file`` becomes relative to ``output_dir``."""
    for patch in result.patches:
        if folder is not None and patch.patch_file:
            patch.patch_file = (Path(folder) / patch.patch_file).as_posix()
        if folder is not None and config.export.save_run_config:
            patch.config_file = RUN_CONFIG_FILENAME
    combined.patches.extend(result.patches)
    if result.patch_arrays is not None:
        combined.patch_arrays = [*(combined.patch_arrays or []), *result.patch_arrays]
    combined.exported_files.extend(result.exported_files)
    combined.image_records.extend(result.image_records)
    combined.discarded.extend(result.discarded)


def crops_over_edge(patches: Sequence[PatchRegion], config: CellPatcherConfig) -> dict[str, object]:
    """Return how many objects a cell run cut, and how many of their crops reach over the image's edge.

    An object is counted once, whatever its number of patches (``split_channels`` makes one per channel).
    Empty for another mode, without a patch, and when each patch has its object's own size.
    """
    if config.mode != "cell" or not patches or config.cell.patch_size == "auto":
        return {}
    crops = {(p.source_relative_path, p.t, p.label_id): p for p in patches}.values()
    over = sum(reaches_over_edge(p, (p.image_height, p.image_width)) for p in crops)
    counts = {"crops": len(crops), "over_edge": over, "side_px": int(config.cell.patch_size)}
    return {"object_set": patches[0].object_set, **counts}


def _write_tables(config: CellPatcherConfig, output_dir: Path, combined: PatchingResult) -> None:
    """Write one run_config.json, patches.csv, images.csv and positions.csv covering every leaf."""
    data = run_config_data(config)  # before the file is created: a refusal leaves none
    output_dir.mkdir(parents=True, exist_ok=True)
    if config.export.save_run_config:
        if counted := crops_over_edge(combined.patches, config):
            data["crops_over_edge"] = counted  # a record of the run: config_from_dict ignores it
        write_run_config(output_dir / RUN_CONFIG_FILENAME, data)
    if config.export.save_metadata_csv:
        combined.metadata_file = str(output_dir / "patches.csv")
        combined.image_table_file = str(output_dir / IMAGE_TABLE_FILENAME)
        combined.position_table_file = str(output_dir / POSITION_TABLE_FILENAME)
        save_metadata_csv(combined.patches, combined.metadata_file)
        save_image_table_csv(combined.image_records, combined.image_table_file)
        save_position_table_csv(combined.image_records, combined.position_table_file)
