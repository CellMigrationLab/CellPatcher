from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np

from cellpatcher.axes import axis_index, normalize_axes, refuse_transposed_inputs, require_spatial_axes
from cellpatcher.config import CellPatcherConfig, CommonConfig, ExtractionConfig
from cellpatcher.delivery import _refuse_file, on_load_normalizer, patch_array, patch_axes, table_run_config
from cellpatcher.io import read_array
from cellpatcher.export import sanitize_filename, written_columns

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised in runtime import checks
    raise ImportError("Install torch to use cellpatcher.torch_dataset.") from exc


SCALE_POLICIES = ("none",)
"""``PatchTensorConfig.scale_policy`` choices: keep the values (normalize with ``config.normalization``)."""
CHANNEL_POLICIES = ("keep", "repeat_to_rgb")
"""``PatchTensorConfig.channel_policy`` choices: keep the channels as exported, or repeat one channel to three."""


@dataclass
class PatchTensorConfig:
    """How a patch array becomes a ``(C, H, W)`` tensor in the torch adapters.

    *scale_policy* has no default (v0.2.0, CP-4): ``"none"``, the only choice, keeps the values
    (normalization is ``config.normalization``). It is refused when omitted, so code written for
    the old default (dividing an integer patch by its dtype maximum) stops with an error instead of
    receiving values up to 65535 times larger without a word.
    *channel_policy* defaults to ``"keep"``, the channels as exported; ``"repeat_to_rgb"`` (the
    default before v0.2.0) repeats a single channel to three, recorded per item
    (``channel_repeat``).
    """

    channel_policy: str = "keep"
    dtype_policy: str = "float32"
    scale_policy: str | None = None
    squeeze_singleton_zt: bool = True
    reject_non_singleton_zt: bool = True
    return_metadata: bool = True

    def __post_init__(self) -> None:
        """Refuse an omitted *scale_policy* and any unknown policy, naming the choices."""
        if self.scale_policy is None:
            raise TypeError(
                "PatchTensorConfig needs an explicit scale_policy (also as the torch datasets' tensor_config): "
                "'none' keeps the values. Normalize patches with config.normalization."
            )
        if self.channel_policy not in CHANNEL_POLICIES:
            raise ValueError("channel_policy must be one of: 'keep', 'repeat_to_rgb'.")
        if self.dtype_policy not in {"float32", "keep"}:
            raise ValueError("dtype_policy must be one of: 'float32', 'keep'.")
        if self.scale_policy not in SCALE_POLICIES:
            raise ValueError("scale_policy must be 'none' (normalize patches with config.normalization).")
        for name in ("squeeze_singleton_zt", "reject_non_singleton_zt", "return_metadata"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool.")


def _squeeze_zt_axes(array: np.ndarray, axes: str, config: PatchTensorConfig) -> tuple[np.ndarray, str]:
    # Torch tensors built here are always 2D-spatial (+ optional channel);
    # T/Z axes of size 1 are just dropped, while a real (non-singleton) T/Z
    # axis means the array wasn't reduced to a single plane upstream and
    # this function refuses to guess which plane to use.
    out = array
    out_axes = axes
    for axis_name in ("T", "Z"):
        if axis_name in out_axes:
            idx = axis_index(out_axes, axis_name)
            size = out.shape[idx]
            if size != 1 and config.reject_non_singleton_zt:
                raise ValueError(
                    "Non-singleton T/Z axes are not supported in patch_array_to_tensor. "
                    "Use prepare_image_for_patching, iter_image_planes_for_patching, "
                    "or iter_cell_planes_for_patching before building Torch datasets."
                )
            if size == 1 and config.squeeze_singleton_zt:
                out = np.take(out, indices=0, axis=idx)
                out_axes = out_axes.replace(axis_name, "")
    return out, out_axes


def channel_repeat(array: np.ndarray, *, axes: str, config: PatchTensorConfig) -> int:
    """Return how many times :func:`patch_array_to_tensor` repeats *array*'s channel: 1 unless it does.

    Parameters
    ----------
    array
        The patch array, before it becomes a tensor.
    axes
        Its axes.
    config
        The tensor settings.

    Returns
    -------
    int
        3 for a single-channel *array* with ``channel_policy="repeat_to_rgb"``, else 1.
    """
    arr = np.asarray(array)
    ax = normalize_axes(axes, arr.ndim)
    channels = arr.shape[axis_index(ax, "C")] if "C" in ax else 1
    return 3 if config.channel_policy == "repeat_to_rgb" and channels == 1 else 1


def patch_array_to_tensor(array, *, axes, config=None):
    cfg = config if config is not None else PatchTensorConfig()
    arr = np.asarray(array)
    ax = normalize_axes(axes, arr.ndim)
    arr, ax = _squeeze_zt_axes(arr, ax, cfg)

    y_idx, x_idx = require_spatial_axes(ax)
    c_idx = axis_index(ax, "C") if "C" in ax else None

    # Torch's convention is channel-first (C, H, W); get there from
    # whatever axis order the array is actually in.
    if c_idx is None:
        # No channel axis at all: add one of size 1.
        chw = arr[np.newaxis, ...]
    else:
        if c_idx == 0 and y_idx == 1 and x_idx == 2 and ax == "CYX":
            chw = arr
        elif ax == "YXC":
            chw = np.transpose(arr, (2, 0, 1))
        else:
            chw = np.moveaxis(arr, c_idx, 0)

    if chw.ndim != 3:
        raise ValueError("patch_array_to_tensor expects a 2D spatial patch with optional channel axis.")

    channels = int(chw.shape[0])
    if cfg.channel_policy == "repeat_to_rgb" and channels not in (1, 3):
        raise ValueError(
            f"channel_policy='repeat_to_rgb' requires 1 or 3 channels, got {channels}. "
            "Use channel_policy='keep' for other channel counts."
        )
    # Grayscale (1-channel) is repeated to 3 channels for models that expect RGB input only
    # when asked; the same function gives each dataset item its ``channel_repeat``.
    repeats = channel_repeat(arr, axes=ax, config=cfg)
    if repeats != 1:
        chw = np.repeat(chw, repeats, axis=0)

    if cfg.dtype_policy == "float32":
        chw = chw.astype(np.float32, copy=False)
    # torch.from_numpy requires a C-contiguous array; the axis moves above
    # can leave a non-contiguous view.
    chw = np.ascontiguousarray(chw)
    tensor = torch.from_numpy(chw)
    return tensor


class PatchTorchDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        images,
        patches,
        *,
        image_axes="YX",
        masks=None,
        mask_axes="YX",
        extraction=None,
        tensor_config=None,
        transform=None,
        extra_metadata_by_image_id=None,
        config=None,
    ):
        """Patches cut lazily from in-memory images, one per item.

        *images* (and *masks*) are arrays: a file path is a ``TypeError`` here, since a folder or
        tree run's files are read only through its preprocessing run
        (:func:`cellpatcher.iter_run_patch_arrays`).

        Each item is built with :func:`cellpatcher.delivery.patch_array`, so it
        equals the patch eager delivery gives: normalized with the patch's
        recorded parameters when it has them (``config.normalization``). Pass
        the run's *config* to cut each patch from its plane (``z0``/``t`` with
        ``common.z_policy``/``t_policy``); it then also replaces *image_axes*,
        *mask_axes* and *extraction*.

        *tensor_config* is required in practice: :class:`PatchTensorConfig` has no default
        ``scale_policy`` (v0.2.0), so leaving it out is a ``TypeError`` naming the choices.
        """
        if isinstance(images, (list, tuple)):
            self._images = list(images)
        else:
            self._images = [images]
        if len(self._images) == 0:
            raise ValueError("images must contain at least one image.")
        for image in self._images:  # at construction, not in a DataLoader worker
            _refuse_file(image, "image")

        self._patches = list(patches)
        if config is None:
            config = CellPatcherConfig(
                mode="whole_fov",
                common=CommonConfig(image_axes=image_axes, mask_axes=mask_axes),
                extraction=extraction if extraction is not None else ExtractionConfig(),
            )
        self._config = config
        # X before Y is refused here, as a file path is, not when an item is loaded in a worker.
        refuse_transposed_inputs(config.common.image_axes, config.common.mask_axes, self._images, masks)
        self._image_axes = config.common.image_axes
        self._mask_axes = config.common.mask_axes
        self._extraction = config.extraction
        self._tensor_config = tensor_config if tensor_config is not None else PatchTensorConfig()
        self._transform = transform
        self._extra_metadata = extra_metadata_by_image_id or {}

        self._image_lookup = {f"image_{idx:04d}": image for idx, image in enumerate(self._images)}

        self._masks = None
        if masks is not None:
            if isinstance(masks, (list, tuple)):
                self._masks = list(masks)
            else:
                self._masks = [masks]
            for mask in self._masks:
                _refuse_file(mask, "mask")
            if len(self._masks) != len(self._images):
                raise ValueError("When masks are provided, number of masks must match number of images.")
            self._mask_lookup = {f"image_{idx:04d}": mask for idx, mask in enumerate(self._masks)}
        else:
            self._mask_lookup = {}

        # Fail fast at construction time (not lazily in __getitem__) if any
        # patch references an image that wasn't provided.
        for patch in self._patches:
            if patch.image_id is None or patch.image_id not in self._image_lookup:
                raise ValueError(f"Unknown image_id for dataset patch: {patch.image_id}")

        if self._extraction.apply_mask:
            if self._masks is None:
                raise ValueError("extraction.apply_mask=True requires masks to be provided.")
            for patch in self._patches:
                if patch.label_id is None:
                    raise ValueError("extraction.apply_mask=True requires every patch.label_id to be set.")

    def __len__(self):
        return len(self._patches)

    def __getitem__(self, index):
        # Extraction/masking/resizing happen lazily per __getitem__ call
        # (rather than eagerly for the whole dataset up front), so this
        # goes through delivery.finish_patch, as every delivery does, but one patch
        # at load time instead of the whole batch at once.
        patch = self._patches[index]
        mask = self._mask_lookup.get(patch.image_id) if self._extraction.apply_mask else None
        array = patch_array(patch, self._image_lookup[patch.image_id], self._config, mask=mask)
        axes = patch_axes(self._config, patch)

        tensor = patch_array_to_tensor(array, axes=axes, config=self._tensor_config)
        if self._transform is not None:
            tensor = self._transform(tensor)

        if not self._tensor_config.return_metadata:
            return tensor

        return {
            "image": tensor,
            "patch_id": patch.patch_id,
            "image_id": patch.image_id,
            "label_id": patch.label_id,
            "patch": patch.to_dict(),
            "extra_metadata": self._extra_metadata.get(patch.image_id, {}),
            "channel_repeat": channel_repeat(array, axes=axes, config=self._tensor_config),
        }


def _load_exported_patch(path):
    in_path = Path(path)
    suffix = in_path.suffix.lower()
    if suffix == ".npy":
        return np.load(in_path)
    return read_array(in_path)


class ExportedPatchTorchDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        metadata_file,
        *,
        root_dir=None,
        axes="YX",
        tensor_config=None,
        transform=None,
        extra_metadata_by_image_id=None,
        filename_column=None,
        prefer_format=None,
    ):
        self._metadata_file = Path(metadata_file)
        if not self._metadata_file.exists():
            raise FileNotFoundError(f"metadata_file not found: {self._metadata_file}")

        self._root_dir = Path(root_dir) if root_dir is not None else self._metadata_file.parent
        self._axes = axes
        self._tensor_config = tensor_config if tensor_config is not None else PatchTensorConfig()
        self._transform = transform
        self._extra_metadata = extra_metadata_by_image_id or {}
        self._filename_column = filename_column

        if prefer_format is not None:
            fmt = str(prefer_format).lower()
            if fmt not in {"npy", "tif", "tiff"}:
                raise ValueError("prefer_format must be one of: 'npy', 'tif', 'tiff'.")
            self._prefer_format = fmt
        else:
            self._prefer_format = None

        # Rows are read into memory once at construction time (rather than
        # streamed per __getitem__ call) so len()/random access both work
        # without re-reading the CSV.
        with self._metadata_file.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            # The full header CellPatcher writes, as read_patch_table requires it (Q-CP-a): a missing
            # column is refused, never read as empty.
            missing = [name for name in written_columns() if name not in fieldnames]
            if missing:
                raise ValueError(
                    f"metadata_file is missing columns CellPatcher writes in every patches.csv: {missing}. "
                    "Export the patches again with this CellPatcher."
                )
            if "repeat" in fieldnames:
                raise ValueError(
                    "metadata_file has a 'repeat' column, which CellPatcher does not write; run CellPatcher again."
                )
            self._rows = list(reader)
        # The rows' run_config.json is checked before any patch is delivered (issue #141): a missing,
        # several or malformed config is refused, never read as "the files hold normalized values".
        self._run_config_data = table_run_config(self._metadata_file, self._rows, folder=self._root_dir)

    def __len__(self):
        return len(self._rows)

    def _run_config(self, row):
        """The run_config.json the table's rows name (checked at construction); None without one."""
        return self._run_config_data

    def _resolve_row_path(self, row: dict) -> Path:
        patch_id = row.get("patch_id")
        if not patch_id:
            raise ValueError("Each metadata row must contain a non-empty patch_id.")

        if self._filename_column is not None:
            if self._filename_column not in row:
                raise ValueError(f"filename_column '{self._filename_column}' is not present in metadata row.")
            filename_value = row.get(self._filename_column)
            if filename_value is None or str(filename_value).strip() == "":
                raise ValueError(f"filename_column '{self._filename_column}' is empty for patch_id '{patch_id}'.")
            out_path = Path(filename_value)
            if not out_path.is_absolute():
                out_path = self._root_dir / out_path
            if not out_path.exists():
                raise FileNotFoundError(f"Exported patch file not found for patch_id '{patch_id}': {out_path}")
            return out_path

        # A `patch_file` column (written by export_patches on every current
        # export) records the exact exported filename. Prefer it over
        # guessing from patch_id, unless the caller asked for a specific
        # resolution strategy via prefer_format.
        if self._prefer_format is None:
            patch_file_value = row.get("patch_file")
            if patch_file_value and str(patch_file_value).strip() != "":
                out_path = Path(patch_file_value)
                if not out_path.is_absolute():
                    out_path = self._root_dir / out_path
                if not out_path.exists():
                    raise FileNotFoundError(f"Exported patch file not found for patch_id '{patch_id}': {out_path}")
                return out_path

        # Last resort: neither filename_column nor patch_file resolved a
        # path, so guess the export filename from patch_id across every
        # supported extension (prefer_format, if set, is tried first).
        stem = sanitize_filename(patch_id)
        all_formats = ["npy", "tif", "tiff"]
        ordered = (
            [self._prefer_format] + [ext for ext in all_formats if ext != self._prefer_format]
            if self._prefer_format is not None
            else all_formats
        )
        candidates = [self._root_dir / f"{stem}.{ext}" for ext in ordered]
        existing = [p for p in candidates if p.exists()]

        if len(existing) == 1:
            return existing[0]
        if len(existing) == 0:
            raise FileNotFoundError(
                f"No exported patch file found for patch_id '{patch_id}' in {self._root_dir}. "
                f"Tried formats: {ordered}"
            )
        # Multiple formats exist: resolve using prefer_format if set
        if self._prefer_format is not None:
            return existing[0]  # candidates already ordered with prefer_format first
        raise ValueError(
            f"Multiple exported patch files found for patch_id '{patch_id}': {', '.join(str(p) for p in existing)}. "
            "Set prefer_format or provide filename_column."
        )

    def __getitem__(self, index):
        row = self._rows[index]
        path = self._resolve_row_path(row)
        # Files exported with normalization.export_values="raw" are
        # normalized on load with the row's parameters (contract §12).
        # A row that cannot be normalized is refused before its file is read.
        normalize = on_load_normalizer(row, self._run_config(row))
        array = normalize(_load_exported_patch(path))

        tensor = patch_array_to_tensor(array, axes=self._axes, config=self._tensor_config)
        if self._transform is not None:
            tensor = self._transform(tensor)

        if not self._tensor_config.return_metadata:
            return tensor

        image_id = row.get("image_id")
        return {
            "image": tensor,
            "patch_id": row.get("patch_id"),
            "image_id": image_id,
            "label_id": row.get("label_id"),
            "patch": row,
            "extra_metadata": self._extra_metadata.get(image_id, {}),
            "path": str(path),
            "channel_repeat": channel_repeat(array, axes=self._axes, config=self._tensor_config),
        }
