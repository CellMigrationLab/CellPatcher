import csv
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import numpy as np

from cellpatcher.positions import POSITION_TABLE_FILENAME, save_position_table_csv
from cellpatcher.types import (
    _NOT_COLUMNS,
    CHANNEL_SEPARATOR,
    IMAGE_TABLE_COLUMNS,
    MASK_FRACTION_PREFIX,
    NORMALIZATION_CHANNELS_COLUMN,
    PARAMETERS_VERSION_COLUMN,
    ImageRecord,
    PatchRegion,
)

# The per-image table written beside every patches.csv (see save_image_table_csv).
IMAGE_TABLE_FILENAME = "images.csv"


def sanitize_filename(value: str) -> str:
    text = str(value).replace(" ", "_")
    text = re.sub(r"[^A-Za-z0-9._-]", "_", text)
    text = text.strip("_")
    return text or "patch"


def patch_metadata_to_rows(patches) -> list[dict]:
    return [patch.to_dict() for patch in patches]


def save_metadata_csv(patches, csv_path):
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header = written_columns()
    exact_index = header.index("normalization_exact")
    header = header[: exact_index + 1] + normalization_columns(patches) + header[exact_index + 1 :]
    header += mask_fraction_columns(patches)
    rows = patch_metadata_to_rows(patches)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows:
            # normalization_exact is written true/false (contract §10).
            if isinstance(row.get("normalization_exact"), bool):
                row["normalization_exact"] = "true" if row["normalization_exact"] else "false"
            writer.writerow({k: row.get(k) for k in header})


def written_columns() -> list[str]:
    """Return the columns every ``patches.csv`` has, in order: the ``PatchRegion`` fields and ``height``/``width``.

    The header follows PatchRegion's own field order, with the computed height/width convenience
    columns right after the x1 coordinate they are derived from. :func:`save_metadata_csv` adds the
    normalization columns of normalized patches and the ``mask_fraction_<name>`` columns.
    """
    header = [f.name for f in fields(PatchRegion) if f.name not in _NOT_COLUMNS]
    x1_index = header.index("x1")
    return header[: x1_index + 1] + ["height", "width"] + header[x1_index + 1 :]


def mask_fraction_columns(patches) -> list[str]:
    """One ``mask_fraction_<name>`` column per mask any patch has a fraction for, in first-seen order."""
    names = dict.fromkeys(name for patch in patches for name in (patch.mask_fractions or {}))
    return [f"{MASK_FRACTION_PREFIX}{name}" for name in names]


def normalization_columns(patches) -> list[str]:
    """The per-channel parameter columns of *patches*, grouped by channel ID (normalization v0.5.0, ADR 0003 HV2).

    ``normalization_parameters_version`` and ``normalization_channels`` (the patch's channel IDs in its C order),
    then one ``Normalization_Offset_<ID>``/``Normalization_Scale_<ID>`` pair for every channel ID any patch has
    parameters for, in sorted ID order; a row of another channel leaves the other pairs blank. None without
    normalization.
    """
    channels = sorted({
        channel
        for patch in patches
        if patch.normalization_parameters is not None
        for channel in patch.normalization_parameters.channels
    })
    if not channels:
        return []
    pairs = [name for c in channels for name in (f"Normalization_Offset_{c}", f"Normalization_Scale_{c}")]
    return [PARAMETERS_VERSION_COLUMN, NORMALIZATION_CHANNELS_COLUMN, *pairs]


def save_image_table_csv(image_records, csv_path):
    """Write the per-image table: one ``images.csv`` row per :class:`ImageRecord`.

    Lists every image the run considered, including those without patches,
    with the shared identity columns of ``patches.csv`` (AGENTS.md §5), the
    image's Y/X size, its number of rows in ``patches.csv``, a
    ``status``/``reason``, its ``position_id`` and the region counts behind
    ``n_patches`` (:data:`~cellpatcher.types.IMAGE_TABLE_COLUMNS`).
    """
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(IMAGE_TABLE_COLUMNS))
        writer.writeheader()
        for record in image_records:
            writer.writerow(record.to_dict())


def image_records_from_patches(patches) -> list[ImageRecord]:
    """One record per source image of *patches*, for callers that give no image records.

    Only images with patches can be known from the patches themselves, so
    every record is ``processed``, and its region counts are its
    ``n_patches`` (the earlier counts are not known here). The pipeline
    passes its own records, which also list the images without patches.
    """
    records: dict[tuple, ImageRecord] = {}
    for patch in patches:
        key = (patch.condition, patch.biological_repeat, patch.technical_repeat, patch.image_id, patch.image_file)
        record = records.get(key)
        if record is None:
            record = records[key] = ImageRecord(
                image_id=patch.image_id,
                condition=patch.condition,
                biological_repeat=patch.biological_repeat,
                technical_repeat=patch.technical_repeat,
                image_file=patch.image_file,
                mask_file=patch.mask_file,
                source_relative_path=patch.source_relative_path,
                image_height=patch.image_height,
                image_width=patch.image_width,
                position_id=patch.position_id,
            )
        record.n_patches += 1
        record.n_regions = record.n_kept = record.n_normalized = record.n_patches
    return list(records.values())


TIFF_PHOTOMETRICS = ("minisblack", "rgb")
"""The photometric interpretations :func:`save_patch_array` writes: channels as planes, or RGB colour."""


def save_patch_array(
    array: np.ndarray,
    path: str | Path,
    *,
    photometric: str = "minisblack",
    planarconfig: str | None = None,
    channel_ids: Sequence[str] | None = None,
) -> None:
    """Write one patch array as ``.npy`` or ``.tif``/``.tiff`` (issue #129).

    A TIFF patch is written with an explicit *photometric*: ``"minisblack"`` (the default: every
    channel is a plane of its own, or with *planarconfig* ``"contig"`` a sample of one Y/X page)
    or ``"rgb"`` (the three channels are R, G and B samples, with
    *planarconfig* ``"separate"`` for a ``...CYX`` array or ``"contig"`` for a ``...YXC`` one), never
    tifffile's guess from the shape, which made any array with 3 or 4 along its first or last axis an
    RGB image. *channel_ids* (the patch's ``channel_ids``, in its C order) are recorded in the TIFF's
    JSON image description as ``"channel_ids"``, beside the ``"shape"`` tifffile writes there
    (``tifffile.TiffFile(path).shaped_metadata[0]``); a ``.npy`` file holds the pixels only. The pixels
    read back with ``read_array`` are the array's, in its shape and dtype, whatever the photometric.
    """
    out = Path(path)
    suffix = out.suffix.lower()
    if suffix not in {".npy", ".tif", ".tiff"}:
        raise ValueError(f"Unsupported export file extension: {out.suffix}")
    if photometric not in TIFF_PHOTOMETRICS:
        raise ValueError(f"photometric must be one of {TIFF_PHOTOMETRICS}, got {photometric!r}.")
    out.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".npy":
        np.save(out, np.asarray(array))
        return

    try:
        import tifffile
    except ImportError as exc:
        raise ImportError("tifffile is required for TIFF export.") from exc
    metadata = {} if channel_ids is None else {"channel_ids": list(channel_ids)}
    tifffile.imwrite(str(out), np.asarray(array), photometric=photometric, planarconfig=planarconfig, metadata=metadata)


def _planes_layout(axes: str | None, ndim: int) -> tuple[str, str | None]:
    """Return the planes layout of an array with *axes*: one page per Y/X image (review of #129).

    tifffile makes a page of the array's last two axes, so a ``...YX`` array is written as is
    (``planarconfig`` None), while an array with one axis after X (``YXC``, ``ZYXC``) is written
    ``"contig"``: each page is one Y/X image and that last axis its samples, not Y pages of X by C
    strips. Without axes recorded, as tifffile's last two axes.
    """
    if axes is not None and len(axes) == ndim and axes[-3:-1] == "YX":
        return "minisblack", "contig"
    return "minisblack", None


def tiff_layout(patch: PatchRegion, array: np.ndarray) -> tuple[str, str | None]:
    """Return the ``(photometric, planarconfig)`` a TIFF of *patch*'s *array* is written with (issue #129).

    RGB only for a patch of an ``rgb`` unit (``patch.image_type``, the type the run declares; never
    judged from the array's shape) that holds its three channels (``"C"`` in ``patch.output_axes``),
    ``"separate"`` when C comes just before Y and X, ``"contig"`` when it is last; every other patch,
    and one channel plane of an ``rgb`` unit, as planes (``"minisblack"``, one page per Y/X image:
    :func:`_planes_layout`).

    Raises
    ------
    ValueError
        For a patch of an ``rgb`` unit whose array has no axes recorded, another number of channels
        than 3, or its C axis elsewhere: it is not written as anything else.
    """
    axes = patch.output_axes
    shape = np.shape(array)
    if patch.image_type != "rgb":
        return _planes_layout(axes, len(shape))
    if axes is None or len(axes) != len(shape):
        raise ValueError(
            f"Patch {patch.patch_id} is of an rgb unit, but its array of shape {shape} has no axes recorded "
            f"(output_axes={axes!r}), so its R, G and B channels cannot be told apart."
        )
    if "C" not in axes:
        return _planes_layout(axes, len(shape))
    if shape[axes.index("C")] != 3:
        raise ValueError(
            f"Patch {patch.patch_id} is of an rgb unit, but holds {shape[axes.index('C')]} channels, not 3."
        )
    if axes.endswith("CYX"):
        return "rgb", "separate"
    if axes.endswith("YXC"):
        return "rgb", "contig"
    raise ValueError(
        f"Patch {patch.patch_id} is of an rgb unit with axes {axes!r}: an RGB TIFF needs C just before Y "
        "and X or last."
    )


def export_patches(
    patches,
    patch_arrays,
    output_dir,
    *,
    image_format="tif",
    save_metadata=True,
    metadata_filename="patches.csv",
    image_records=None,
    image_table_filename=IMAGE_TABLE_FILENAME,
) -> list[str]:
    """Save every patch array as a file named by its ``patch_id`` and, optionally, the metadata.

    A TIFF patch is written as planes (``minisblack``), or as RGB for a patch of an ``rgb`` unit
    (:func:`tiff_layout`), with its ``channel_ids`` in its description (:func:`save_patch_array`).

    With *save_metadata*, ``patches.csv`` (*metadata_filename*) and the
    per-image table ``images.csv`` (*image_table_filename*,
    :func:`save_image_table_csv`) and the per-position table ``positions.csv``
    (:func:`~cellpatcher.positions.save_position_table_csv`) are written in *output_dir*. The table
    lists *image_records* (the pipeline passes one per input image, with
    those that gave no patch), or, when None, the images of *patches*.
    """
    if output_dir is None:
        raise ValueError("output_dir is required for export.")
    if len(patches) != len(patch_arrays):
        raise ValueError("patches and patch_arrays must have the same length.")

    fmt = str(image_format).lower()
    if fmt not in {"tif", "tiff", "npy"}:
        raise ValueError("image_format must be one of: 'tif', 'tiff', 'npy'.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sanitizing patch_id for use as a filename can collapse otherwise
    # distinct ids into the same string (e.g. differing only by characters
    # that both get replaced); check for that up front so a collision fails
    # loudly instead of one patch silently overwriting another's file.
    candidate_filenames = [f"{sanitize_filename(patch.patch_id)}.{fmt}" for patch in patches]
    counts = Counter(candidate_filenames)
    duplicate_filenames = sorted(name for name, count in counts.items() if count > 1)
    if duplicate_filenames:
        preview = ", ".join(duplicate_filenames[:5])
        raise ValueError(f"Duplicate export filenames detected after sanitization: {preview}")

    # Every TIFF's layout first, so a patch that cannot be written stops the export before any file.
    layouts = [tiff_layout(patch, array) if fmt != "npy" else ("minisblack", None)
               for patch, array in zip(patches, patch_arrays, strict=True)]
    saved_files: list[str] = []
    for patch, array, (photometric, planarconfig) in zip(patches, patch_arrays, layouts, strict=True):
        filename = f"{sanitize_filename(patch.patch_id)}.{fmt}"
        path = out_dir / filename
        save_patch_array(array, path, photometric=photometric, planarconfig=planarconfig, channel_ids=patch.channel_ids)
        saved_files.append(str(path))
        # Stamp patch_file before the metadata CSV is written below, so
        # that CSV records the exact filename each patch was saved as.
        patch.patch_file = filename

    if save_metadata:
        save_metadata_csv(patches, out_dir / metadata_filename)
        if image_records is None:
            image_records = image_records_from_patches(patches)
        save_image_table_csv(image_records, out_dir / image_table_filename)
        save_position_table_csv(image_records, out_dir / POSITION_TABLE_FILENAME)

    return saved_files


class PatchTableError(ValueError):
    """A ``patches.csv`` cannot be read back as patches; the message lists every problem with its line."""


# Columns that are not PatchRegion fields: the computed size and the parameters' records.
_OTHER_COLUMNS = {"height", "width", PARAMETERS_VERSION_COLUMN, NORMALIZATION_CHANNELS_COLUMN}
_INTEGER_TEXT = re.compile(r"[+-]?[0-9]+")
# A per-channel parameter column: Normalization_Offset_<ID> or Normalization_Scale_<ID>, the ID a Spec Token.
_PARAMETER_COLUMN = re.compile(r"Normalization_(Offset|Scale)_[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*")
_BOOLEAN_TEXT = {"true": True, "false": False}


def _field_kinds() -> dict[str, tuple[type, bool]]:
    """PatchRegion column -> (int, float, bool, str or tuple, the channel IDs; whether it may be None)."""
    import typing

    hints = typing.get_type_hints(PatchRegion)
    kinds = {}
    for item in fields(PatchRegion):
        if item.name in _NOT_COLUMNS:
            continue
        arguments = typing.get_args(hints[item.name])
        optional = type(None) in arguments
        base = next((kind for kind in (arguments or (hints[item.name],)) if kind is not type(None)), str)
        kinds[item.name] = (tuple if typing.get_origin(base) is tuple else base, optional)
    return kinds


def _typed(text: str, kind: type, optional: bool, column: str):
    """The value of one CSV cell, as :func:`save_metadata_csv` wrote it; ValueError otherwise."""
    if text == "":
        if optional:
            return None
        raise ValueError(f"{column} is empty")
    if kind is str:
        return text
    if kind is tuple:  # channel_ids: canonical channel IDs in C order, ";"-separated (issue #125)
        from morphobricks_normalization.channels import check_channel_ids

        return check_channel_ids(text.split(CHANNEL_SEPARATOR), column)
    if kind is bool:
        value = _BOOLEAN_TEXT.get(text.lower())
        if value is None:
            raise ValueError(f"{column}={text!r} is not true or false")
        return value
    if kind is int:
        if not _INTEGER_TEXT.fullmatch(text):
            raise ValueError(f"{column}={text!r} is not an integer")
        return int(text)
    if kind is float:
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{column}={text!r} is not a number") from None
        if not np.isfinite(value):
            raise ValueError(f"{column}={text!r} is not a finite number")
        return value
    raise TypeError(f"no reader for {column} ({kind})")


def _read_run_config(
    csv_path: Path, names: set[str], problems: list[str], *, folder: Path | None = None
) -> dict | None:
    """Return the ``run_config.json`` the rows' ``config_file`` names (in *folder*, else the CSV's), or None."""
    import json

    named = names - {""}
    if not named:
        return None
    if "" in names:
        problems.append("only some rows name a config_file; CellPatcher names it in every row or in none")
        return None
    if len(named) > 1:
        problems.append(f"the rows name several config files {sorted(named)}; CellPatcher writes one per table")
        return None
    path = (Path(folder) if folder is not None else csv_path.parent) / named.pop()
    if not path.is_file():
        problems.append(f"config file {path} does not exist")
        return None
    try:
        run_config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problems.append(f"config file {path} cannot be read as JSON: {exc}")
        return None
    if not isinstance(run_config, dict):
        problems.append(f"config file {path} holds a {type(run_config).__name__}, not the JSON object CellPatcher writes")
        return None
    from cellpatcher.run_config_file import run_config_version

    try:
        run_config_version(run_config, f"config file {path}")
    except ValueError as exc:
        problems.append(str(exc))
        return None
    return run_config


def _table_cells(path: Path) -> tuple[list[str], list[tuple[int, dict]]]:
    """The header and the rows (with their line numbers) of a ``patches.csv``, as written.

    The table's structure is checked before any value is read, so a cell is
    never shifted to another column, filled in or lost: an unclosed quote
    (which would swallow the following lines into one cell), a quoted cell
    holding a line break (CellPatcher writes none), a row with fewer or more
    cells than the header has columns, a repeated column name and a column
    name with leading or trailing whitespace are refused, naming the line or
    the column. Blank lines are skipped, as before.

    Raises
    ------
    PatchTableError
        Listing every structural problem.
    """
    problems: list[str] = []
    records: list[tuple[int, list[str]]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, strict=True)
        start = 1
        try:
            for cells in reader:
                records.append((start, cells))
                start = reader.line_num + 1
        except csv.Error as exc:
            problems.append(
                f"line {start}: not a well-formed CSV row ({exc}); a cell's quote is not closed, "
                "or a quote stands inside a cell"
            )
    records = [(line, cells) for line, cells in records if cells]  # blank lines
    header = records[0][1] if records else []
    for index, name in enumerate(header, start=1):
        if name != name.strip():
            problems.append(f"column {index} {name!r} has leading or trailing whitespace")
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            problems.append(f"duplicate column {name!r} (columns {', '.join(map(str, indices))})")
    rows: list[tuple[int, dict]] = []
    for line, cells in records[1:]:
        for index, cell in enumerate(cells[: len(header)]):
            if "\n" in cell or "\r" in cell:
                problems.append(
                    f"line {line}, column {header[index]!r}: a quoted cell runs over several lines "
                    "(an unclosed quote?)"
                )
        if len(cells) != len(header):
            difference = len(cells) - len(header)
            problems.append(
                f"line {line}: {abs(difference)} {'more' if difference > 0 else 'fewer'} cell(s) than "
                f"the header has columns ({len(cells)} for {len(header)})"
            )
        rows.append((line, dict(zip(header, cells))))
    if problems:
        raise PatchTableError(f"{path}: " + "; ".join(problems))
    return header, rows


def read_patch_table(csv_path) -> tuple[list[PatchRegion], dict | None]:
    """Read a ``patches.csv`` back as :class:`PatchRegion` objects, with its ``run_config.json``.

    The typed inverse of :func:`patch_metadata_to_rows`/:func:`save_metadata_csv`
    (D86 API C2), for the bricks that read CellPatcher's patches instead of
    parsing the table themselves. Every column is read with its
    ``PatchRegion`` field's type: integers from integer text only (``"12.0"``
    is refused), booleans from ``true``/``false`` in any case, an empty cell
    as None (refused for a field that cannot be None: ``patch_id``, the
    rectangle, ``touches_border``, ``valid``); labels and ids stay text
    (``"001"`` is not a number). ``height``/``width`` must equal the
    rectangle's; ``mask_fraction_<name>`` columns give ``mask_fractions``;
    ``Normalization_Offset_<ID>``/``Normalization_Scale_<ID>`` with
    ``normalization_parameters_version`` give ``normalization_parameters``, read with
    the normalization settings of the run config, and ``normalization_channels`` the
    patch's channel IDs in its C order (tables written before normalization v0.5.0,
    with ``..._C<i>`` columns, are refused row by row: run CellPatcher again). A
    column CellPatcher does not write (``repeat`` among them), a table without
    one of the columns every ``patches.csv`` has (:func:`written_columns`), and
    two rows with one ``patch_id`` are refused: nothing is defaulted. The
    table's structure is checked first: an unclosed quote, a row with fewer
    or more cells than the header, and a repeated or padded column name are
    refused, naming the line or column, never filled in or shifted.

    Parameters
    ----------
    csv_path
        The ``patches.csv``.

    Returns
    -------
    tuple
        The patches in row order, and the ``run_config.json`` the rows'
        ``config_file`` names, relative to the CSV's folder, as a dict (None
        when no row names one).

    Raises
    ------
    FileNotFoundError
        If the table does not exist.
    PatchTableError
        (a ``ValueError``) listing every problem: a missing column
        (any of :func:`written_columns`), a cell that is not of
        its field's type, a rectangle that is not one, an unknown or
        duplicate column, a column name with leading or trailing whitespace,
        an unclosed quote (or a cell holding a line break), a row with fewer
        or more cells than the header, a duplicate ``patch_id``, or a config
        file that is missing, not a JSON object, or not the same for every
        row; each with its line or column.
    """
    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"The patch table {path} does not exist.")
    header, rows = _table_cells(path)
    lines = [line for line, _ in rows]
    rows = [row for _, row in rows]

    kinds = _field_kinds()
    problems: list[str] = []
    known = set(kinds) | _OTHER_COLUMNS
    unknown = [
        name for name in header
        if name not in known
        and name == name.strip()  # a padded name is reported by _table_cells
        and not name.startswith(MASK_FRACTION_PREFIX)
        and not _PARAMETER_COLUMN.fullmatch(name)
    ]
    if unknown:
        problems.append(f"columns CellPatcher does not write: {unknown}")
    missing = [name for name in written_columns() if name not in header]
    if missing:
        problems.append(f"missing columns {missing}")
    if problems:
        raise PatchTableError(f"{path}: " + "; ".join(problems))

    run_config = _read_run_config(path, {row.get("config_file") or "" for row in rows}, problems)
    settings = (run_config or {}).get("normalization") or {}
    patches: list[PatchRegion] = []
    for line, row in zip(lines, rows):
        row_problems: list[str] = []
        values = {}
        for name in header:
            if name in kinds:
                try:
                    values[name] = _typed(row[name] or "", *kinds[name], name)
                except ValueError as exc:
                    row_problems.append(str(exc))
        fractions = {}
        for name in header:
            if name.startswith(MASK_FRACTION_PREFIX) and row[name]:
                try:
                    fractions[name[len(MASK_FRACTION_PREFIX):]] = _typed(row[name], float, False, name)
                except ValueError as exc:
                    row_problems.append(str(exc))
        if fractions:
            values["mask_fractions"] = fractions
        has_parameters = any(
            row[name] for name in header
            if name.startswith("Normalization_")
        )
        if has_parameters:
            if run_config is None:
                row_problems.append(
                    "normalization parameters cannot be read without the run_config.json naming the "
                    "normalization settings (no config_file)"
                )
            else:
                from cellpatcher.normalization import normalization_fields

                try:
                    values.update(normalization_fields(row, settings))
                except ValueError as exc:
                    row_problems.append(f"normalization parameters: {exc}")
        if not row_problems:
            try:
                patch = PatchRegion(**values)
            except ValueError as exc:
                row_problems.append(str(exc))
            else:
                for name, size in (("height", patch.height), ("width", patch.width)):
                    if name in header and row[name] != str(size):
                        row_problems.append(f"{name}={row[name]!r} is not the rectangle's {size}")
        if row_problems:
            problems.append(f"line {line} (patch_id {row.get('patch_id')!r}): " + "; ".join(row_problems))
        else:
            patches.append(patch)
    counts = Counter(patch.patch_id for patch in patches)
    repeated = sorted(patch_id for patch_id, count in counts.items() if count > 1)
    if repeated:
        problems.append(f"patch_id values on several rows: {repeated[:10]}")
    if problems:
        raise PatchTableError(f"{path}: " + "; ".join(problems))
    return patches, run_config
