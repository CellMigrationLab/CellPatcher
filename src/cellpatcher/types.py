from dataclasses import dataclass, field, fields, replace


@dataclass
class PatchRegion:
    """Coordinate-first patch descriptor used across the backend.

    Active spatial coordinates in the current backend are 2D ``y0/y1/x0/x1``.

    Multidimensional-workflow metadata (populated when a plane was selected
    via ``run_patching(..., image_metadata=...)``; ``None`` otherwise):
    - ``z0/z1``, ``t``, ``c``

    Reserved metadata fields for future multidimensional workflows:
    - ``center_z``

    Reserved metadata fields for future rejected-region diagnostics:
    - ``valid``, ``reason``

    Current pipeline behavior:
    - only accepted patches are returned;
    - ``valid`` is always ``True`` and ``reason`` is always ``None`` for every
      patch currently returned by the pipeline — these fields are reserved for
      future rejected-patch reporting and are not yet populated.

    Ecosystem/provenance fields (populated by a file run (:func:`cellpatcher.run_folder`)/
    ``export_patches`` when the corresponding information is available;
    ``None`` when a caller uses the low-level ``run_patching`` directly
    without supplying it). ``condition``/``biological_repeat``/``technical_repeat``/
    ``image_file``/``mask_file``/``patch_file`` are the shared MorphoBricks CSV columns
    (see AGENTS.md §5); ``output_height``/``output_width``/``config_file``
    exist so a single CSV row is enough to deterministically reconstruct the
    exported patch array without re-deriving it from the run's config file.
    - ``condition``, ``biological_repeat``: experimental group / biological
      replicate label, from ``CellPatcherConfig.common``.
    - ``technical_repeat``: technical replicate within the biological repeat
      (a well, a dish, a coverslip), from ``CellPatcherConfig.common`` or
      per image from ``image_metadata``; never a biological repeat. Tree runs
      stamp ``SINGLE_TECHNICAL_REPEAT_LABEL`` (``"single"``) when a biological
      repeat folder holds its images directly.
    - ``patch_id``: run-independent id built from ``position_id``,
      ``object_set``, the plane indices and the patch's label or rectangle
      (grammar in :mod:`cellpatcher.ids`); never from the image's place in
      the run. ``image_id`` (``image_<index>``) is that place, kept for
      joining ``images.csv`` and for rebuilding patches from a run's image
      list; it is not an identity across runs.
    - ``position_id``: stable spatial acquisition-position identifier, shared
      by all Z/C/T planes from one XY position. Always filled by
      ``run_patching``: the one supplied in ``image_metadata`` (non-empty
      text, kept verbatim), otherwise the image name without its extension
      (one file is one position, D85); an in-memory image with neither is
      refused.
    - ``object_set``: the mask a ``cell``-mode patch's ``label_id`` belongs
      to (``common.object_set``, else in file runs the
      description's mask ID, issue #145; in memory ``"mask"`` when none
      names it); ``None`` in other modes.
    - ``image_file``, ``mask_file``: source filenames, from folder-based runs.
    - ``patch_file``: exported patch filename, from ``export_patches``.
    - ``output_height``, ``output_width``: final exported array shape, which
      can differ from ``height``/``width`` (the raw region size) when
      ``ExtractionConfig.output_size`` resizes the patch.
    - ``config_file``: path to the full run config JSON saved alongside the
      metadata CSV, capturing every parameter (strategy, seed, extraction,
      matching) needed to reproduce this run's coordinates deterministically.
    - ``source_relative_path``: the source image's path relative to the
      experiment root, with ``/`` separators, from where it sits in the
      folder tree (``control/img.tif`` for an image directly in ``control/``;
      never the ``single`` output folders; a linked image or folder keeps the
      link's path, as in the preprocessing brick). Links the patch to the preprocessing
      brick's ``plane_id``. Filled by file runs, or per image from
      ``image_metadata``; ``None`` otherwise.
    - ``normalization_method``, ``normalization_scope``, ``normalization_group``,
      ``normalization_exact``: the normalization applied to the patch
      (``config.normalization``): ``(pixels - offset) / scale`` per channel.
      ``None`` when normalization is off.
    - ``normalization_parameters``: the normalization brick's ``Parameters``
      of the patch (one offset and scale per channel of the image it holds),
      or ``None``. Not a column itself: :meth:`to_dict` writes it as one
      ``Normalization_Offset_<ID>``/``Normalization_Scale_<ID>`` pair per
      channel ID (normalization v0.5.0, Spec ADR 0003 HV2), with
      ``normalization_parameters_version``. The parameters' channels are sorted IDs.
    - ``normalization_channels``: the patch's channel IDs in its own C order
      (``None`` without normalization), written as the ``;``-separated column
      ``normalization_channels`` beside the parameter columns.
    - ``channel_ids``: the canonical ID of every channel plane the patch holds,
      in its own C order (issue #125): a described run's ``Fov.channel_ids``
      for a patch of every channel, ``(channel_id,)`` for a patch of one
      channel; in memory, from ``image_metadata["channel_ids"]``. Filled
      whatever the normalization and splitting settings; ``None`` without IDs,
      or for a plane without ``c`` given the IDs of several channels. Written
      as the ``;``-separated column ``channel_ids``.
    - ``image_type``: the image type of the patch's unit, ``"channels"`` or
      ``"rgb"`` (issue #129): a described run's ``Fov.image_type``; in memory
      ``image_metadata["image_type"]``, or ``"rgb"`` with
      ``normalization.image_type="rgb"``; ``None`` when nothing declares one.
      Not a column: it only decides how :func:`~cellpatcher.export.export_patches`
      writes a TIFF patch (RGB for an ``rgb`` unit, planes otherwise).
    - ``image_height``, ``image_width``: the Y/X size of the source image
      (plane) the rectangle ``y0/y1/x0/x1`` lies in; set by ``run_patching``
      for every patch, whether or not arrays are extracted.
    - ``pad_top``, ``pad_bottom``, ``pad_left``, ``pad_right``: rows/columns
      of ``extraction.constant_values`` added on each side of the patch where
      its rectangle extends past the image (``extraction.pad_mode="constant"``;
      for a cell patch the ``requested_*`` square, ``y0/y1/x0/x1`` staying inside),
      before any resizing; 0 when nothing was padded (``"clip"`` never pads).
    - ``resized``: whether ``extraction.output_size`` changed the patch's Y/X
      shape (``False`` when no output size is set, or when the patch already
      had that size and resizing left it unchanged).
    - ``output_axes``: the axes of the delivered/exported array, in order
      (e.g. ``"CYX"``; ``"YX"`` for a split channel; a kept Z or T axis stays).
      Exported TIFF/NPY files carry no axes of their own (a TIFF patch records
      its ``channel_ids`` in its description, :func:`~cellpatcher.export.save_patch_array`).
    The padding, ``resized`` and ``output_axes`` fields, like
    ``output_height``/``output_width``, are ``None`` unless arrays were
    extracted (``common.extract_arrays=True`` or ``export.enabled=True``).
    """
    patch_id: str
    image_id: str | None = None
    mode: str | None = None
    condition: str | None = None
    biological_repeat: str | None = None
    technical_repeat: str | None = None
    position_id: str | None = None
    image_file: str | None = None
    mask_file: str | None = None
    y0: int = 0
    y1: int = 0
    x0: int = 0
    x1: int = 0
    # Multidimensional workflows (Z-stack, time series, channel selection).
    z0: int | None = None
    z1: int | None = None
    t: int | None = None
    c: int | None = None
    label_id: int | None = None
    center_y: float | None = None
    center_x: float | None = None
    center_z: float | None = None
    touches_border: bool = False
    area_px: int | None = None
    patch_file: str | None = None
    output_height: int | None = None
    output_width: int | None = None
    config_file: str | None = None
    # Reserved for future rejected-patch reporting (e.g. background suppression reason).
    valid: bool = True
    reason: str | None = None
    # Appended after every earlier field so existing CSV columns keep their
    # order (docs/advanced/normalization_contract.md §10).
    source_relative_path: str | None = None
    # How the patch was normalized (docs/advanced/normalization_contract.md §10); all
    # None when normalization is off.
    normalization_method: str | None = None
    normalization_scope: str | None = None
    normalization_group: str | None = None
    normalization_exact: bool | None = None
    # Geometry of the source image and of the delivered/exported array, so a
    # reader of the exported files needs neither the source image nor
    # CellPatcher's rules to know what each array holds. Appended after every
    # earlier field so existing CSV columns keep their order.
    image_height: int | None = None
    image_width: int | None = None
    pad_top: int | None = None
    pad_bottom: int | None = None
    pad_left: int | None = None
    pad_right: int | None = None
    resized: bool | None = None
    output_axes: str | None = None
    # The object set (mask) a cell-mode patch's label belongs to; part of
    # patch_id (cellpatcher.ids). Appended last so earlier columns keep
    # their order.
    object_set: str | None = None
    # The patch-geometry contract shared with the bricks (MorphoFeature
    # decision D84, CellPatcher#33). Appended after every earlier field so
    # existing CSV columns keep their order.
    # requested_*: the rectangle intended before clipping to the image (the
    # centred square of a cell patch, the full tile of a partial grid tile);
    # equal to y0/y1/x0/x1 when nothing was clipped, so comparing them is the
    # clipping test.
    requested_y0: int | None = None
    requested_y1: int | None = None
    requested_x0: int | None = None
    requested_x1: int | None = None
    # Whether y0/y1/x0/x1 meet an image edge (every mode).
    patch_touches_image_border: bool | None = None
    # Cell mode only: whether the object's own pixels meet an image edge.
    object_touches_image_border: bool | None = None
    # whole_fov_square only: the patch_id of the whole-FOV region the square
    # covers, and the square's place along the long side (0, 1, ...).
    parent_id: str | None = None
    square_index: int | None = None
    # The canonical channel ID of c (CP-3): a described run's Fov.channel_ids[c] for that image, so
    # one channel has one ID whatever its C index in each image; None without c. Appended after every
    # earlier field so existing CSV columns keep their order; patch_id keeps c.
    channel_id: str | None = None
    # The canonical ID of every channel plane the patch holds, in its C order (issue #125): a described
    # run's Fov.channel_ids (the order the resolver's selections index), or (channel_id,) for a patch of
    # one channel; in memory image_metadata["channel_ids"]. Filled whatever the normalization and
    # splitting settings; None only without IDs. Written as the ";"-separated channel_ids column, after
    # channel_id, so existing CSV columns keep their order.
    channel_ids: tuple[str, ...] | None = None
    # Mask name -> share of y0/y1/x0/x1 in that mask's foreground, for the
    # fraction masks given to run_patching; cell patches also carry
    # "own_object" (the share inside the object's own label). Not a column
    # itself: to_dict() writes one mask_fraction_<name> column per mask.
    mask_fractions: dict | None = field(default=None, repr=False)
    # The patch's channel IDs in its own C order, for normalization_parameters (whose channels
    # are sorted IDs): normalization v0.5.0 applies each channel by its ID, never by position.
    # Not a field column: to_dict() writes it as normalization_channels (";"-separated) with the
    # parameter columns, so a run without normalization keeps its columns.
    normalization_channels: tuple[str, ...] | None = field(default=None, repr=False)
    # The normalization brick's Parameters. Not a column itself: to_dict()
    # writes it as the per-channel Normalization_Offset_<ID>/
    # Normalization_Scale_<ID> columns, which export.save_metadata_csv places
    # right after normalization_exact. Last, so the fields before it are
    # still exactly the CSV's columns in order.
    normalization_parameters: object | None = field(default=None, repr=False)
    # The image type the patch's unit declares (issue #129): "channels" or "rgb", a described run's
    # Fov.image_type, in memory image_metadata["image_type"] (or "rgb" under normalization.image_type="rgb").
    # None when nothing declares one. Not a column: it only chooses how export_patches writes a TIFF (RGB
    # only for an rgb unit's patch, every other patch as planes), so patches.csv keeps its columns.
    image_type: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # y0/x0 are always required (defaulted to 0), so their ranges are
        # validated unconditionally.
        if self.y1 <= self.y0:
            raise ValueError(f"Invalid y coordinates: y1 ({self.y1}) must be greater than y0 ({self.y0}).")
        if self.x1 <= self.x0:
            raise ValueError(f"Invalid x coordinates: x1 ({self.x1}) must be greater than x0 ({self.x0}).")

        # z0/z1 are optional (a patch may not carry Z information at all),
        # but if either is set both must be, and as a half-open range like
        # y0/y1 and x0/x1.
        if (self.z0 is None) != (self.z1 is None):
            raise ValueError("z0 and z1 must both be provided together for 3D regions.")
        if self.z0 is not None and self.z1 is not None and self.z1 <= self.z0:
            raise ValueError(f"Invalid z coordinates: z1 ({self.z1}) must be greater than z0 ({self.z0}).")

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def has_z(self) -> bool:
        return self.z0 is not None and self.z1 is not None

    def to_dict(self) -> dict:
        """The ``patches.csv`` row: every field, ``height``/``width``, and the per-channel parameter columns."""
        data = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in _NOT_COLUMNS}
        data["height"] = self.height
        data["width"] = self.width
        if self.channel_ids is not None:
            data["channel_ids"] = CHANNEL_SEPARATOR.join(self.channel_ids)
        if self.normalization_parameters is not None:
            data.update(normalization_channel_columns(self.normalization_parameters, self.normalization_channels))
        for name, fraction in (self.mask_fractions or {}).items():
            data[f"{MASK_FRACTION_PREFIX}{name}"] = fraction
        return data


CHANNEL_SEPARATOR = ";"
"""The separator of the channel IDs of one ``patches.csv`` cell (``channel_ids``, ``normalization_channels``)."""

# PatchRegion fields written as several columns of their own, not as one, or (image_type) not written.
_NOT_COLUMNS = ("normalization_parameters", "normalization_channels", "mask_fractions", "image_type")
MASK_FRACTION_PREFIX = "mask_fraction_"


def normalization_channel_columns(parameters, channels: tuple[str, ...] | None = None) -> dict[str, str]:
    """The per-channel columns of *parameters*: the parameters' version, *channels* and the ID-named pairs.

    ``normalization_parameters_version`` (normalization v0.5.0), ``normalization_channels`` (the patch's channel
    IDs in its C order, ``;``-separated; blank when not known) and one
    ``Normalization_Offset_<ID>``/``Normalization_Scale_<ID>`` pair per channel ID, grouped by channel.
    """
    columns = {
        name: value
        for name, value in parameters.to_columns().items()
        if name.startswith(PARAMETER_PREFIXES) or name == PARAMETERS_VERSION_COLUMN
    }
    columns[NORMALIZATION_CHANNELS_COLUMN] = CHANNEL_SEPARATOR.join(channels) if channels else ""
    return columns


PARAMETER_PREFIXES = ("Normalization_Offset_", "Normalization_Scale_")
PARAMETERS_VERSION_COLUMN = "normalization_parameters_version"
NORMALIZATION_CHANNELS_COLUMN = "normalization_channels"


EMPTY_REGION = "empty_region"
"""The reason of an image (plane) whose random-mode sampling mask has no foreground pixel.

Spec ADR 0005 BM8: a patch set sampled in an empty region (``mask != 0`` holds no pixel) has no
patch, is recorded with this reason in ``images.csv`` and ``positions.csv``, and never refuses
the plane, the image or the run.
"""


def no_patch_reason(
    n_regions: int, n_kept: int, n_normalized: int, n_patches: int, n_empty_region_planes: int = 0
) -> str | None:
    """Why counts that gave no patch gave none, at the step that removed the last one; None with patches.

    *n_empty_region_planes* counts the planes sampled in an empty region (:data:`EMPTY_REGION`):
    with no region generated at all, that is the reason.
    """
    if n_patches > 0:
        return None
    if n_regions == 0 and n_empty_region_planes > 0:
        return EMPTY_REGION
    if n_regions == 0:
        return "the patch mode generated no region in this image"
    if n_kept == 0:
        return f"the filters removed all {n_regions} region(s)"
    if n_normalized == 0:
        return (
            f"normalization discarded all {n_kept} patch(es): "
            "they cannot be normalized from their own pixels"
        )
    return "no patch was kept"


# Columns of the per-image table (``images.csv``), written beside every
# ``patches.csv``. The identity columns use exactly the names ``patches.csv``
# uses (AGENTS.md §5), so the two tables join on them.
IMAGE_TABLE_COLUMNS = (
    "condition",
    "biological_repeat",
    "technical_repeat",
    "image_id",
    "image_file",
    "mask_file",
    "source_relative_path",
    "image_height",
    "image_width",
    "n_patches",
    "status",
    "reason",
    # Appended after the first release of the table, so earlier columns keep
    # their positions: the image's position (AGENTS.md §5, empty when neither
    # supplied nor defaulted) and its counts before n_patches, which tell a
    # mode that generated no region from filters or normalization removing all.
    "position_id",
    "n_regions",
    "n_kept",
    "n_normalized",
)


# The texts of an image's metadata an ImageRecord keeps: its provenance, its position and the canonical
# IDs of a preprocessing run's description.
IMAGE_RECORD_TEXTS = (
    "image_file", "mask_file", "source_relative_path", "position_id", "repeat_group", "condition_id",
    "technical_repeat_id",
)


@dataclass
class ImageRecord:
    """One input image of a run, and what became of it: a row of ``images.csv``.

    Every image the run considered gets one record, including images that
    gave no patch, so a reader of ``patches.csv`` can tell an image without
    patches from one that was never patched. The counts follow the image's
    regions through the pipeline: ``n_regions`` generated by the patch mode,
    ``n_kept`` left by the filters, ``n_normalized`` left by normalization
    (decision D8 discards the patches that cannot be normalized; equal to
    ``n_kept`` without normalization) and ``n_patches`` rows written to
    ``patches.csv`` (one per channel with ``split_channels``).
    ``position_id`` is the one every patch of the image carries: supplied
    via ``image_metadata``, the ``split_channels`` default, or None.

    ``status`` (see :attr:`status`) is ``"processed"`` (at least one patch),
    ``"no_patches"`` (patched, none kept; :attr:`reason` says at which step)
    or ``"skipped"`` (``skip_reason`` set: the image had nothing to patch).
    ``n_empty_region_planes`` (not a column) counts the image's planes whose random-mode sampling
    mask was empty: they have no patch, and an image whose every plane is so has the reason
    :data:`EMPTY_REGION` (Spec ADR 0005 BM8).
    """

    image_id: str
    condition: str | None = None
    biological_repeat: str | None = None
    technical_repeat: str | None = None
    image_file: str | None = None
    mask_file: str | None = None
    source_relative_path: str | None = None
    image_height: int | None = None
    image_width: int | None = None
    n_regions: int = 0
    n_kept: int = 0
    n_normalized: int = 0
    n_patches: int = 0
    skip_reason: str | None = None
    position_id: str | None = None
    # The canonical IDs of a preprocessing run that has a description (RunInputs'
    # Fov.repeat_group/condition_id/technical_repeat_id); None otherwise. Not images.csv columns:
    # they only reach positions.csv (POSITION_TABLE_COLUMNS).
    repeat_group: str | None = None
    condition_id: str | None = None
    technical_repeat_id: str | None = None
    n_empty_region_planes: int = 0

    @classmethod
    def of_planes(cls, image_id: str, planes: "list[ImageRecord]") -> "ImageRecord":
        """Return the record of the image *image_id*: its first plane's, with the counts of all its *planes* summed."""
        counters = ("n_regions", "n_kept", "n_normalized", "n_patches", "n_empty_region_planes")
        counts = {counter: sum(getattr(plane, counter) for plane in planes) for counter in counters}
        return replace(planes[0], image_id=image_id, **counts)

    @property
    def status(self) -> str:
        if self.skip_reason is not None:
            return "skipped"
        return "processed" if self.n_patches > 0 else "no_patches"

    @property
    def reason(self) -> str | None:
        """Why the image has no patch; ``None`` when it has patches."""
        if self.skip_reason is not None:
            return self.skip_reason
        return no_patch_reason(
            self.n_regions, self.n_kept, self.n_normalized, self.n_patches, self.n_empty_region_planes
        )

    def to_dict(self) -> dict:
        """The ``images.csv`` row: :data:`IMAGE_TABLE_COLUMNS` only."""
        return {column: getattr(self, column) for column in IMAGE_TABLE_COLUMNS}

