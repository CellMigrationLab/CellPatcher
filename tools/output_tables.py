"""Write docs/output-tables.md, the columns of CellPatcher's three tables, from the code.

Usage, from the repository's root: ``PYTHONPATH=src python tools/output_tables.py`` writes the page;
``tests/test_output_tables.py`` fails when it is out of date. The column names and their order come from the package;
their meaning and unit are declared here, and a column of the package without one stops the script.
"""

from __future__ import annotations

from pathlib import Path

from cellpatcher import export, types
from cellpatcher.positions import POSITION_TABLE_COLUMNS

PAGE = Path(__file__).resolve().parents[1] / "docs" / "output-tables.md"

# One entry per row of the page: the columns it describes, their meaning and unit ("-": none).
LABELS = (
    ("condition", "biological_repeat", "technical_repeat"),
    "The image's labels (`single` for a missing folder level)",
    "-",
)
PATCHES = [
    (
        ("patch_id",),
        "The patch's identifier ([patch identity](advanced/configuration_reference.md#patch-identity))",
        "-",
    ),
    (
        ("image_id",),
        "`image_0000`, ...: numbered again in every folder of patch files, so **not unique** by itself",
        "-",
    ),
    (("mode",), "`cell`, `grid`, `random`, `whole_fov` or `whole_fov_square`", "-"),
    LABELS,
    (("position_id",), "The XY acquisition position; shared by every plane and channel of one position", "-"),
    (("image_file", "mask_file"), "The source image and mask file names (`mask_file` empty without a mask)", "-"),
    (
        ("y0", "y1", "x0", "x1"),
        "The rectangle in the source image, counted from 0; `y0` is in it, `y1` is not",
        "pixels",
    ),
    (("height", "width"), "`y1 - y0`, `x1 - x0`", "pixels"),
    (("z0", "z1"), "The Z plane, half-open, one plane thick; empty without a Z plane", "plane, from 0"),
    (("t", "c"), "The time point and channel; empty when the patch keeps every one", "index, from 0"),
    (("label_id",), "The object's label in the mask (cell mode)", "-"),
    (
        ("center_y", "center_x"),
        "The patch centre; in cell mode the object's centre (`cell.center_on`), before clipping",
        "pixels",
    ),
    (("center_z",), "Reserved; empty", "-"),
    (("touches_border",), "The rectangle touches the image border; in cell mode, the object's own pixels do", "-"),
    (("area_px",), "The object's area (cell mode); the area of the rectangle in the other modes", "pixels²"),
    (("patch_file",), "The patch file, relative to `patches.csv`", "-"),
    (("output_height", "output_width"), "Y/X size of the exported array (differs when resized or padded)", "pixels"),
    (("config_file",), "The run's `run_config.json`", "-"),
    (("valid", "reason"), "Reserved; always `True` and empty", "-"),
    (("source_relative_path",), "The image's path under the experiment folder, `/`-separated", "-"),
    (("normalization_method",), "For example `percentile 1-99.8`; empty without normalization", "-"),
    (("normalization_scope",), "The scope used; empty without normalization", "-"),
    (
        ("normalization_group",),
        "What the parameters come from: the repeat group (`biological_repeat`), `<source_relative_path>` (`fov`), "
        "the `plane_id` (`plane`) or `<source_relative_path>::<patch_id>` (`patch`); `::t=<t>` is added with "
        "`per_time_point`",
        "-",
    ),
    (("normalization_exact",), "`true` for exact parameters, `false` when approximated from histograms", "-"),
    (
        ("normalization_parameters_version", "normalization_channels"),
        "`2`, and the channel IDs in the patch's order (`;`-separated). **Only with normalization**",
        "-",
    ),
    (
        ("Normalization_Offset_<ID>", "Normalization_Scale_<ID>"),
        "One pair per channel ID, sorted by ID: normalized = (pixel - offset) / scale. A split-channel patch fills "
        "only its channel's pair. **Only with normalization**",
        "pixel values of the image",
    ),
    (("image_height", "image_width"), "Y/X size of the source image", "pixels"),
    (
        ("pad_top", "pad_bottom", "pad_left", "pad_right"),
        "Filled rows and columns added before resizing; 0 when not padded",
        "pixels",
    ),
    (("resized",), "`extraction.output_size` changed the patch's Y/X shape", "-"),
    (("output_axes",), "The axes of the exported array, for example `CYX` (the files carry none)", "-"),
    (("object_set",), "The object set of `label_id` (cell mode)", "-"),
    (
        ("requested_y0", "requested_y1", "requested_x0", "requested_x1"),
        "The rectangle before it was clipped to the image; equal to `y0`, ... when not clipped",
        "pixels",
    ),
    (("patch_touches_image_border",), "The rectangle meets an image edge", "-"),
    (("object_touches_image_border",), "The object's own pixels meet an image edge (cell mode)", "-"),
    (("parent_id", "square_index"), "`whole_fov_square`: the whole-FOV patch, and the square's place in it", "-"),
    (("channel_id",), "The channel ID of `c`; empty when the patch holds every channel", "-"),
    (("channel_ids",), "The channel IDs the patch holds, in its order, `;`-separated", "-"),
    (
        ("mask_fraction_<name>",),
        "Share of the rectangle inside a mask: `own_object` (cell mode, the object's own label) or a mask given "
        "to `run_patching(fraction_masks=...)`. **Only when the run has one**",
        "0 to 1",
    ),
]
IMAGES = [
    LABELS,
    (("image_id",), "As in `patches.csv`", "-"),
    (("image_file", "mask_file", "source_relative_path"), "As in `patches.csv`; empty when not known", "-"),
    (("image_height", "image_width"), "Y/X size of the image; empty for a skipped image", "pixels"),
    (("n_patches",), "The image's rows in `patches.csv` (one per channel with `split_channels`)", "patches"),
    (("status",), "`processed`, `no_patches` or `skipped`", "-"),
    (("reason",), "Why there is no patch ([reasons](advanced/configuration_reference.md#imagescsv))", "-"),
    (("position_id",), "As in `patches.csv`, also for an image without patches", "-"),
    (
        ("n_regions", "n_kept", "n_normalized"),
        "Patches the mode made, left after filters, after normalization; before `split_channels`, 0 when skipped",
        "regions",
    ),
]
POSITIONS = [
    LABELS,
    (("position_id",), "As in `patches.csv`", "-"),
    (
        ("repeat_group", "condition_id", "technical_repeat_id"),
        "The IDs of the run's description; empty only in memory when not given",
        "-",
    ),
    (("n_source_images",), "The position's rows in `images.csv`", "images"),
    (("source_relative_paths", "image_files", "mask_files"), "JSON lists of the source images' values", "-"),
    (("status",), "What became of the position ([statuses](advanced/configuration_reference.md#positionscsv))", "-"),
    (("reason",), "Why there is no patch, and which images were skipped; empty for `analysed`", "-"),
    (("n_regions", "n_kept", "n_normalized"), "Sums over the position's images", "regions"),
    (("n_patches",), "Sum over the position's images", "patches"),
    (("schema_version",), "`1`", "-"),
]

HEADER = """<!-- Written by tools/output_tables.py: edit that script, not this page. -->

# Columns of the output tables

The three CSV files of a run's [output folder](advanced/configuration_reference.md#output-folder). Read names as
text (`dtype=str`): Excel and a plain `pandas.read_csv` turn a folder named `01` into 1. Pixel positions and sizes
are pixels of the images, not micrometres.

## Which columns identify a row and join the tables

| Table | One row per | Identified by |
|---|---|---|
| `patches.csv` | patch | `patch_id` |
| `images.csv` | input image | `condition`, `biological_repeat`, `technical_repeat`, `image_id` |
| `positions.csv` | position (field of view) | `condition`, `biological_repeat`, `technical_repeat`, `position_id` |

Join `patches.csv` to `images.csv` on the four columns of `images.csv`, and either of them to `positions.csv` on the
four of `positions.csv`. **Do not join on `image_id` or `image_file` alone:** different folders reuse them.
([Example](usage.md#join-the-tables))
"""


def patch_columns() -> list[str]:
    """Return every column ``patches.csv`` can have, in order; a name with ``<...>`` stands for one per ID."""
    columns = export.written_columns()
    after = columns.index("normalization_exact") + 1
    parameters = [types.PARAMETERS_VERSION_COLUMN, types.NORMALIZATION_CHANNELS_COLUMN]
    parameters += [f"{prefix}<ID>" for prefix in types.PARAMETER_PREFIXES]
    return columns[:after] + parameters + columns[after:] + [f"{types.MASK_FRACTION_PREFIX}<name>"]


def tables() -> list[tuple[str, list[str], list]]:
    """Return each file, its columns from the package, and the rows that describe them."""
    return [
        ("patches.csv", patch_columns(), PATCHES),
        ("images.csv", list(types.IMAGE_TABLE_COLUMNS), IMAGES),
        ("positions.csv", list(POSITION_TABLE_COLUMNS), POSITIONS),
    ]


def _table(file: str, columns: list[str], entries: list) -> str:
    """Return the section of one file; refuse a column without a meaning or unit, and a meaning without a column."""
    empty = [names for names, meaning, unit in entries if not (meaning.strip() and unit.strip())]
    if empty:
        raise ValueError(f"{file}: empty meaning or unit for {empty}")
    described = [name for names, _, _ in entries for name in names]
    if sorted(described) != sorted(columns):
        raise ValueError(
            f"{file}: without a meaning {sorted(set(columns) - set(described))}; "
            f"no such column {sorted(set(described) - set(columns))}; or a column is described twice"
        )
    rows = sorted(entries, key=lambda entry: columns.index(entry[0][0]))
    lines = [f"## `{file}`", "", "| Column | Meaning | Unit |", "|---|---|---|"]
    lines += [f"| {', '.join(f'`{name}`' for name in names)} | {meaning} | {unit} |" for names, meaning, unit in rows]
    return "\n".join(lines) + "\n"


def page() -> str:
    """Return the whole page."""
    return "\n".join([HEADER, *(_table(*table) for table in tables())])


if __name__ == "__main__":
    PAGE.write_text(page(), encoding="utf-8")
