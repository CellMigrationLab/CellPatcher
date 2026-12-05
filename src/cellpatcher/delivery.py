"""Deliver patches one at a time, or from exported files (``docs/normalization_contract.md`` §12).

Besides the eager arrays of ``run_patching(... extract_arrays=True)`` and the
exported files, patches can be delivered:

- **lazily**, with :func:`iter_patch_arrays` (or :func:`patch_array` for one
  patch): each patch is rebuilt from its source image with the pipeline's own
  steps (plane, extract, normalize with the patch's recorded parameters, mask,
  resize, channel), so only one patch, and one image or plane, is in memory at
  a time; ``cellpatcher.torch_dataset.PatchTorchDataset`` is built on it. The
  images are arrays (``run_patching``); a file run's patches are read
  through their preprocessing run with :func:`cellpatcher.iter_run_patch_arrays`;
- **from exported files**, with :func:`iter_exported_patches` (or
  :func:`load_exported_patch`): files exported with
  ``normalization.export_values="raw"`` are normalized on load with each row's
  ``Normalization_Offset_<ID>``/``Normalization_Scale_<ID>`` columns, each channel
  by its ID in the row's ``normalization_channels`` order (tables written before
  normalization v0.5.0 are refused); parameters are never recomputed.

All delivery modes give the same arrays for the same configuration (raw files
of resized or masked patches up to float32 rounding).
"""

from __future__ import annotations

import csv
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from cellpatcher.axes import normalize_axes, refuse_transposed_image_axes, refuse_transposed_mask_axes
from cellpatcher.export import PatchTableError, _read_run_config
from cellpatcher.extract import extract_patch
from cellpatcher.io import read_array
from cellpatcher.masking import apply_label_mask_to_patch
from cellpatcher.normalization import parameters_from_row
from cellpatcher.patch_normalization import PatchNormalization, channel_order_from_row
from cellpatcher.planes import apply_plane_choice, patch_plane_choice, select_mask_plane
from cellpatcher.resize import resize_patch
from cellpatcher.run_config_file import delivery_config, run_config_version
from cellpatcher.setting_checks import check_run_settings

if TYPE_CHECKING:
    from cellpatcher.config import CellPatcherConfig
    from cellpatcher.planes import PlaneChoice
    from cellpatcher.types import PatchRegion


def patch_axes(config, patch) -> str:
    """Axes of a patch's delivered array: the image's, without resolved Z/T planes or a split channel."""
    common = config.common
    choice = patch_plane_choice(patch, common.image_axes, common)
    axes = "".join(axis for axis in normalize_axes(common.image_axes) if choice.value(axis) is None)
    if splits_channel(config, patch, axes):
        axes = axes.replace("C", "")
    return axes


def patch_array(
    patch: PatchRegion, image: np.ndarray, config: CellPatcherConfig, *, mask: np.ndarray | None = None
) -> np.ndarray:
    """Rebuild one patch's array from its source image, as the pipeline delivers it.

    Parameters
    ----------
    patch
        A ``PatchRegion`` from a run with *config* (its ``z0``/``t``, ``c``,
        ``label_id`` and ``normalization_*`` fields are used).
    image
        Its source image, in ``config.common.image_axes``, as an array. A file
        path is refused: the patches of a file run are delivered with
        :func:`cellpatcher.iter_run_patch_arrays`, through their preprocessing run.
    config
        The run's ``CellPatcherConfig``.
    mask
        The image's mask (array or path) when ``extraction.apply_mask`` is on.

    Returns
    -------
    numpy.ndarray
        The patch, normalized (float32) when the patch records a
        normalization, with :func:`patch_axes`.
    """
    check_run_settings(config)  # the config is mutable: re-checked where it is used
    common = config.common
    choice = patch_plane_choice(patch, common.image_axes, common)
    plane, axes = _image_plane(image, choice, config)
    mask_plane, mask_axes = _mask_plane(mask, choice, config)
    return finish_patch(patch, plane, axes, mask_plane, mask_axes, config)


def iter_patch_arrays(
    patches: Iterable[PatchRegion],
    images: Sequence,
    config: CellPatcherConfig,
    *,
    masks: Sequence | None = None,
) -> Iterator[tuple]:
    """Yield ``(patch, array)`` for every patch, one at a time (lazy delivery).

    Parameters
    ----------
    patches
        ``PatchRegion`` objects of one run (``run_patching`` or one leaf of a
        file run); their ``image_id`` (``image_<index>``) indexes
        *images*. A run with ``extract_arrays=False`` and no export gives
        them, with their normalization recorded, without holding any array.
    images
        The run's source images, in image order, as arrays (a file path is
        refused: see :func:`cellpatcher.iter_run_patch_arrays` for folder and
        tree runs).
    config
        The run's ``CellPatcherConfig``.
    masks
        The images' masks, in the same order, when ``extraction.apply_mask``
        is on.

    Yields
    ------
    tuple
        ``(patch, array)``; each array equals the one eager delivery gives.
    """
    check_run_settings(config)  # the config is mutable: re-checked where it is used
    common = config.common
    plane_cache: dict = {}
    mask_cache: dict = {}
    for patch in patches:
        index = int(patch.image_id.rsplit("_", 1)[1])
        choice = patch_plane_choice(patch, common.image_axes, common)
        key = (index, choice.t, choice.z)
        if key not in plane_cache:
            plane_cache.clear()  # one plane in memory at a time
            plane_cache[key] = _image_plane(images[index], choice, config)
        plane, axes = plane_cache[key]
        mask_plane, mask_axes = None, None
        if masks is not None and masks[index] is not None:
            if key not in mask_cache:
                mask_cache.clear()
                mask_cache[key] = _mask_plane(masks[index], choice, config)
            mask_plane, mask_axes = mask_cache[key]
        yield patch, finish_patch(patch, plane, axes, mask_plane, mask_axes, config)


def load_exported_patch(row: Mapping, *, root_dir, run_config: Mapping | None = None) -> np.ndarray:
    """Load one exported patch named by a ``patches.csv`` row, normalized.

    Files exported with ``normalization.export_values="raw"`` (from
    *run_config*, the run's ``run_config.json``) are normalized on load with
    the row's parameter columns; normalized
    files and runs without normalization are returned as stored. A row CellPatcher cannot normalize
    (parameter columns written before normalization v0.5.0) is refused before its file is read.
    """
    normalize = on_load_normalizer(row, run_config)
    return normalize(read_array(Path(root_dir) / str(row["patch_file"])))


def iter_exported_patches(metadata_file, *, root_dir=None) -> Iterator[tuple[dict, np.ndarray]]:
    """Yield ``(row, array)`` for every patch of an exported ``patches.csv``, normalized on load.

    *root_dir* is where ``patch_file`` paths are relative to: the CSV's
    folder by default. Each row's ``config_file`` (``run_config.json``) says
    whether its files hold raw values; see :func:`load_exported_patch`.

    The rows' config association is checked when this is called, before any
    patch is delivered (issue #141), with the check of
    :func:`cellpatcher.read_patch_table` (:func:`cellpatcher.export.table_run_config`):
    a ``config_file`` that is missing, named by only some rows, not one file
    for every row, not a JSON object or not a run config version this
    CellPatcher reads is refused (``PatchTableError``), and so are rows with
    normalization parameters that name none.
    """
    metadata_file = Path(metadata_file)
    root = Path(root_dir) if root_dir is not None else metadata_file.parent
    with metadata_file.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    run_config = table_run_config(metadata_file, rows, folder=root)
    return _iter_rows(rows, root, run_config)


def _iter_rows(rows: list[dict], root: Path, run_config: dict | None) -> Iterator[tuple[dict, np.ndarray]]:
    for row in rows:
        yield row, load_exported_patch(row, root_dir=root, run_config=run_config)


def table_run_config(csv_path: str | os.PathLike, rows: list[dict], *, folder: Path) -> dict | None:
    """Return the one ``run_config.json`` the rows of a ``patches.csv`` name, checked before delivery.

    :func:`cellpatcher.read_patch_table`'s check, for the readers of exported files (issue #141):
    the ``config_file`` (in *folder*) must be named by every row or by none, be one file, exist,
    hold a JSON object and be a run config version this CellPatcher reads. Rows with normalization
    parameters and no ``config_file`` are refused too: whether their files hold raw values is unknown.
    None when no row names a config file and none has parameters.

    Raises
    ------
    PatchTableError
        Listing every problem.
    """
    problems: list[str] = []
    names = {row.get("config_file") or "" for row in rows}
    run_config = _read_run_config(Path(csv_path), names, problems, folder=folder)
    if run_config is None and not problems and any(_has_parameters(row) for row in rows):
        problems.append("rows hold normalization parameters but name no config_file")
    if problems:
        raise PatchTableError(
            f"{csv_path}: " + "; ".join(problems) + ". The patches are not delivered: without their run's "
            "run_config.json raw values could be returned as normalized ones. Keep the run_config.json "
            "CellPatcher wrote beside the table, or export the patches again."
        )
    return run_config


def _has_parameters(row: Mapping) -> bool:
    return any(isinstance(name, str) and name.startswith("Normalization_") and value for name, value in row.items())


def on_load_normalizer(row: Mapping, run_config: Mapping | None) -> Callable[[np.ndarray], np.ndarray]:
    """Return what loading does to a row's file: normalize raw values with the row's parameters, or nothing.

    Everything is read from the row and *run_config* here, before the file: a row whose parameters cannot be
    read (columns written before normalization v0.5.0) is refused without reading any pixel.
    """
    if run_config is not None:
        run_config_version(run_config, "run_config.json")
    elif row.get("config_file"):
        raise ValueError(
            f"The row of patch {row.get('patch_id')!r} names the config file {row['config_file']!r}, but no run "
            "config was given: without it whether the file holds raw values cannot be told (issue #141). Pass "
            "that run_config.json's content as run_config, or use cellpatcher.iter_exported_patches."
        )
    settings = (run_config or {}).get("normalization") or {}
    if settings.get("export_values") != "raw":
        return _as_stored
    parameters = parameters_from_row(row, settings)
    if parameters is None:
        return _as_stored
    patch = _row_patch(row)
    clip = settings.get("clip")
    normalization = PatchNormalization(parameters, channel_order_from_row(row))
    axes = patch_axes(delivery_config(run_config, "run_config.json", patch.source_relative_path), patch)
    return lambda array: normalization.apply(array, axes, clip=tuple(clip) if clip else None)


def _as_stored(array: np.ndarray) -> np.ndarray:
    """Return a loaded patch file unchanged (normalized files, runs without normalization)."""
    return array


def raw_export_array(patch, plane, plane_axes: str, array, config) -> np.ndarray:
    """The file content of a patch exported with ``export_values="raw"`` (contract §12).

    The raw crop in the source dtype when the patch is only cropped; with
    resizing or ``apply_mask``, the delivered (normalized) *array* mapped back
    to raw units as float32 (owner decision), so normalizing on load gives
    the delivered array up to float32 rounding, a NaN mask fill included.
    """
    normalization = PatchNormalization.from_patch(patch)
    axes = plane_axes
    if config.extraction.apply_mask or config.extraction.output_size is not None:
        if splits_channel(config, patch, axes):
            axes = axes.replace("C", "")
        return normalization.unapply(array, axes)
    raw = extract_patch(
        plane, patch, axes=axes, pad_mode=config.extraction.pad_mode, constant_values=config.extraction.constant_values
    )
    if splits_channel(config, patch, axes):
        raw = np.take(raw, patch.c, axis=axes.index("C"))
    return raw


def _image_plane(image: np.ndarray, choice: PlaneChoice, config: CellPatcherConfig) -> tuple[np.ndarray, str]:
    """Return the plane *choice* of an in-memory image, refusing a file path or X before Y."""
    _refuse_file(image, "image")
    refuse_transposed_image_axes(config.common.image_axes)
    return apply_plane_choice(image, config.common.image_axes, choice)


def _mask_plane(
    mask: np.ndarray | None, choice: PlaneChoice, config: CellPatcherConfig
) -> tuple[np.ndarray | None, str | None]:
    """Return the mask plane for *choice* of an in-memory mask, refusing a file path or X before Y."""
    if mask is None:
        return None, None
    _refuse_file(mask, "mask")
    refuse_transposed_mask_axes(config.common.mask_axes)
    mask = np.asarray(mask)
    return select_mask_plane(mask, normalize_axes(config.common.mask_axes, mask.ndim), choice)


def _refuse_file(source: object, what: str) -> None:
    """Refuse a file path: since v0.2.0 files are read only through the preprocessing run (CP-2b)."""
    if isinstance(source, (str, os.PathLike)):
        raise TypeError(
            f"Lazy delivery takes the {what}s of run_patching as arrays; got the path {source}. Since CellPatcher "
            "v0.2.0 an image or mask file is read only through its preprocessing run (design v0.4 §6): deliver "
            "the patches of a file run with cellpatcher.iter_run_patch_arrays(patches, config)."
        )


def splits_channel(config: CellPatcherConfig, patch: PatchRegion, axes: str) -> bool:
    """Return whether *patch* is one channel of a split image (``extraction.split_channels``)."""
    return bool(config.extraction.split_channels and patch.c is not None and "C" in axes)


def finish_patch(
    patch: PatchRegion,
    plane: np.ndarray,
    axes: str,
    mask_plane: np.ndarray | None,
    mask_axes: str | None,
    config: CellPatcherConfig,
    normalization: PatchNormalization | None = None,
) -> np.ndarray:
    """Return the delivered array of *patch* cut from *plane* (axes *axes*): steps 3 to 6 of the pipeline.

    The one implementation every delivery uses: the eager arrays and files of ``run_patching``,
    :func:`iter_patch_arrays`, ``iter_run_patch_arrays`` and the Torch datasets.

    Crop (padded as ``extraction.pad_mode`` says), take the patch's channel when it is a split
    channel patch, normalize with *normalization* (None: the one recorded on the patch, if any),
    clear the pixels outside its label when ``extraction.apply_mask`` (from *mask_plane*), then
    resize to ``extraction.output_size``. Channels are independent at every step, so taking the
    channel first gives the values of splitting the finished patch.
    """
    extraction = config.extraction
    array = extract_patch(
        plane, patch, axes=axes, pad_mode=extraction.pad_mode, constant_values=extraction.constant_values
    )
    image_axes = axes
    if splits_channel(config, patch, axes):
        array = np.take(array, patch.c, axis=axes.index("C"))
        image_axes = axes.replace("C", "")
    if normalization is None:
        normalization = PatchNormalization.from_patch(patch)
    if normalization is not None:
        array = normalization.apply(array, image_axes, clip=config.normalization.clip)
    if extraction.apply_mask:
        if mask_plane is None:
            raise ValueError("extraction.apply_mask=True needs the images' masks (masks=...).")
        labels = extract_patch(mask_plane, patch, axes=mask_axes, pad_mode=extraction.pad_mode, constant_values=0)
        array = apply_label_mask_to_patch(
            array,
            labels,
            label_id=patch.label_id,
            image_axes=image_axes,
            label_axes=mask_axes,
            fill_value=extraction.mask_fill_value,
        )
    if extraction.output_size is not None:
        array = resize_patch(array, axes=image_axes, output_size=extraction.output_size, order=extraction.resize_order)
    return array


def _row_patch(row: Mapping):
    """The fields of a ``patches.csv`` row that :func:`patch_axes` needs."""

    def number(name):
        value = row.get(name)
        return None if value in (None, "") else int(value)

    return SimpleNamespace(
        patch_id=row.get("patch_id"),
        source_relative_path=row.get("source_relative_path") or None,
        z0=number("z0"),
        t=number("t"),
        c=number("c"),
    )
