from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from morphobricks_normalization.records import SINGLE
from morphobricks_normalization.settings import DEFAULT_PERCENTILE

from cellpatcher.fractions import check_choice
from cellpatcher.setting_checks import (
    MODES,
    check_cell_settings,
    check_common_settings,
    check_export_settings,
    check_extraction_settings,
    check_filter_settings,
    check_grid_settings,
    check_match_settings,
    check_normalization_settings,
    check_partial_mode,
    check_random_settings,
    check_whole_fov_settings,
)


@dataclass(slots=True)
class CommonConfig:
    # The axes of in-memory arrays given to run_patching (canonical, Y before X). Folder and
    # tree runs read each image and mask in the roles the preprocessing run recorded, refuse
    # other values than "YX" and do not record them in run_config.json (design v0.4 §6).
    image_axes: str = "YX"
    mask_axes: str = "YX"
    output_dir: str | None = None
    extract_arrays: bool = False
    # The output folder of the clean preprocessing run (v0.4) a file run reads its
    # images, masks and labels through (RunInputs, design v0.4 §6); required for file runs.
    preprocessing_run: str | None = None
    # The shared-CSV-contract labels (AGENTS.md §5) of in-memory run_patching; None is "single",
    # as for a missing folder level. File runs take each image's from the run and
    # refuse other values. technical_repeat (well/dish/coverslip) is overridden per image by
    # image_metadata["technical_repeat"].
    condition: str | None = SINGLE  # "single": the label of an absent folder level (cellpatcher.io)
    biological_repeat: str | None = SINGLE
    technical_repeat: str | None = SINGLE
    # How a Z or T axis of the images becomes 2D planes before patching
    # (cellpatcher.planes). "keep": every patch keeps all planes along the
    # axis (the behaviour before these options existed). "all": one patch
    # per plane; "first"/"select" (with z_index/t_index): one plane. T and Z
    # differ: every T length works, but Z>1 is refused under every z_policy
    # (issue #83). CellPatcher combines no planes: there is no Z projection.
    # Masks follow the image's planes when they have the same Z/T length and
    # are shared otherwise.
    z_policy: str = "keep"
    z_index: int | None = None
    t_policy: str = "keep"
    t_index: int | None = None
    # The object set of cell-mode patches (the `object_set` column and a level of patch_id,
    # cellpatcher.ids). None: file runs name it with the description's mask ID the
    # resolver bound (issue #145), in-memory run_patching "mask". Set it to name
    # it explicitly; image_metadata["object_set"] overrides it per image.
    object_set: str | None = None

    def __post_init__(self) -> None:
        check_common_settings(self)


@dataclass(slots=True)
class CellConfig:
    """Parameters of ``mode='cell'``.

    Masks are object sets (decision D47, 2026-10-26; Spec ADR 0005): an
    integer ``instances`` mask is used as stored, each non-zero value one
    object (an ``instances`` mask holding 0 and 1 is one object, label 1).
    CellPatcher labels no mask. A mask the run's description declares
    ``binary`` has no object ids: it is an object set only in a described
    file run, through the explicit per-request ``binary_mask_policy``, which
    is passed to the preprocessing run's resolver (``MaskRequest(mask_id,
    "objects", binary_mask_policy)``). ``None`` (no policy; there is no
    default) leaves it refused with ``A_MASK_NOT_INSTANCES`` before any pixel
    is read; ``"connected_components"`` makes the resolver record the
    conversion (8-connected, fixed: Spec ADR 0005 BM1), which preprocessing's
    ``RunInputs.read_objects`` applies and ``run_config.json`` copies under
    ``mask_conversions``. In memory nothing is converted: a boolean or float
    object set is ``A_MASK_NOT_INSTANCES``, and ``binary_mask_policy`` is
    refused (BM4). ``binary_mask_connectivity`` is gone (BM1): a config that
    names it is refused as an unknown key. Labels are checked with the
    preprocessing brick's ``check_labels`` (decision D-b): negative labels and
    labels above the int32 maximum are refused.

    ``patch_size="auto"`` here (``run_patching``, the internal file run) sizes each
    patch to its own object's bounding box. Through the run folder (``cellpatcher.run_folder``,
    ``cellpatcher run`` and the notebook) ``"auto"`` is one size fitted to the run's largest kept
    object (Spec ADR 0012 FP3), and the config holds that fitted integer.
    """

    patch_size: int | str = "auto"
    center_on: str = "bbox_center"
    exclude_border: bool = True
    min_area: int = 1
    max_area: int | None = None
    binary_mask_policy: str | None = None

    def __post_init__(self) -> None:
        check_cell_settings(self)


@dataclass(slots=True)
class RandomConfig:
    """Parameters of ``mode='random'``.

    ``seed_scope`` chooses the identity each image's seed is derived from
    (:func:`cellpatcher.ids.random_seed`): ``"plane_channel"`` (the default,
    the behaviour before the option existed) ``position_id``, t, z and c, so
    every plane and channel gets other rectangles; ``"plane"`` ``position_id``,
    t and z, so every channel of a plane gets the same rectangles;
    ``"position"`` ``position_id`` only, so every plane of a position gets the
    same rectangles (a position followed over time).

    ``min_mask_fraction`` (with a sampling mask) is the least share of a
    draw's pixels in the mask's foreground. ``None`` (the default, F8): any
    overlap; an explicit ``0``: a non-empty mask excludes no draw (an empty one gives no patch at every
    fraction, Spec ADR 0005 BM8). Draw sequence:
    :mod:`cellpatcher.strategies.random`.
    """

    patch_size: int = 128
    n_patches: int = 100
    seed: int | None = 0
    seed_scope: str = "plane_channel"
    min_mask_fraction: float | None = None

    def __post_init__(self) -> None:
        check_random_settings(self)


@dataclass(slots=True)
class WholeFOVConfig:
    """Parameters of ``mode='whole_fov'``.

    ``square_cover`` adds, after each whole-FOV region, the squares that cover
    it for square-input consumers: ⌈long side ÷ short side⌉ squares of the
    short side, evenly spaced along the long side (the first at 0, the last
    flush with the far edge), mode ``"whole_fov_square"``, each recording its
    whole-FOV region in ``parent_id``. A square image gives one square equal
    to the region.
    """

    square_cover: bool = False

    def __post_init__(self) -> None:
        check_whole_fov_settings(self)


@dataclass(slots=True)
class GridConfig:
    tile_size: int = 128
    overlap: float = 0.0
    include_partial: bool = False
    # How include_partial=True covers the far edge. "flush" (the historical
    # behaviour) keeps the clipped edge tiles and adds a full tile flush with
    # the far edge, which overlaps its neighbours. "clipped" keeps only the
    # clipped edge tiles: with overlap=0 every pixel is in exactly one tile.
    partial_mode: str = "flush"

    def __post_init__(self) -> None:
        check_grid_settings(self)

    def check_partial_mode(self) -> None:
        """Refuse an unknown ``partial_mode``, or ``"clipped"`` without ``include_partial``.

        Also called by the grid strategy, since fields edited after
        construction (attribute assignment) skip
        ``__post_init__``.
        """
        check_partial_mode(self)


@dataclass(slots=True)
class FilterConfig:
    min_foreground_fraction: float | None = None
    foreground_threshold: float | str | None = None
    min_mean_intensity: float | None = None

    def __post_init__(self) -> None:
        check_filter_settings(self)


@dataclass(slots=True)
class ExportConfig:
    enabled: bool = False
    save_metadata_csv: bool = True
    image_format: str = "tif"
    # Write run_config.json next to the exported patches (a file run,
    # cellpatcher.orchestration.patch_run, writes one for every folder).
    save_run_config: bool = True

    def __post_init__(self) -> None:
        check_export_settings(self)


@dataclass(slots=True)
class ExtractionConfig:
    pad_mode: str = "clip"
    constant_values: float = 0.0
    output_size: int | tuple[int, int] | None = None
    resize_order: int = 1
    apply_mask: bool = False
    mask_fill_value: float = 0.0
    # Export one single-channel patch per channel of each region instead of one multichannel patch
    # (requires a "C" axis): True for every channel, or a list of canonical channel IDs for only those,
    # resolved in each image by its own channel IDs (a file run's description, CP-3; image_metadata
    # "channel_ids" in memory). Never by position (owner decision of 13 November 2026).
    split_channels: bool | list[str] = False

    def __post_init__(self) -> None:
        # output_size: None (no resize), an int (square) or a (height, width) pair of ints.
        check_extraction_settings(self)

    def split_channel_indices(self, channel_ids: Sequence[str] | None, channel_count: int) -> tuple[int, ...]:
        """Return the C indices that get a single-channel patch in an image whose channels are *channel_ids*.

        Every channel for ``split_channels=True``, none for False, and for a list of IDs the C index of
        each in this image, in increasing order (one ID may be a different C index in another image).

        Raises
        ------
        ValueError
            For image channel IDs that are not distinct canonical IDs (the normalization brick's
            ``check_channel_ids``; checked whatever ``split_channels`` is), for a list of IDs when the image
            has no channel ID per channel, or an ID the image does not have.
        """
        from morphobricks_normalization.channels import check_channel_ids

        if channel_ids is not None:
            channel_ids = check_channel_ids(channel_ids, 'image_metadata["channel_ids"]')  # e.g. ["DNA", "DNA"]
        if isinstance(self.split_channels, bool):
            return tuple(range(channel_count)) if self.split_channels else ()
        if channel_ids is None or len(channel_ids) != channel_count:
            raise ValueError(
                f"extraction.split_channels names channel IDs ({', '.join(self.split_channels)}), but the image's "
                f"{channel_count} channel(s) are not named by ID ({channel_ids!r}). A file run names them from its "
                'description; for an in-memory image give image_metadata["channel_ids"], one ID per C index.'
            )
        missing = [channel for channel in self.split_channels if channel not in channel_ids]
        if missing:
            raise ValueError(
                f"extraction.split_channels names {', '.join(missing)}, which the image (channels "
                f"{', '.join(channel_ids)}) does not have. Name channel IDs every image has."
            )
        return tuple(sorted(list(channel_ids).index(channel) for channel in self.split_channels))


@dataclass(slots=True)
class NormalizationConfig:
    """Normalization with the statistics of the preprocessing brick (``docs/advanced/normalization_contract.md``).

    Off by default, which keeps patching exactly as before. When enabled,
    each patch is normalized after extraction, before masking and resizing,
    as ``(pixels - offset) / scale`` per channel, in float32 and without
    clipping; the parameters are written to ``patches.csv``.

    Attributes
    ----------
    enabled
        Normalize the patches.
    plane_histograms
        The preprocessing brick's ``plane_histograms.parquet``, in its output
        folder, read through its ``RunInputs``; needed except for ``"patch"``.
    manifest
        The run's ``run_manifest.json``: None, or the one in the table's
        folder (another file is refused).
    experiment_root, masks_root
        For ``run_patching`` at a CSV scope: where the run's experiment and masks
        folder are now, if moved since the run (None: where it recorded them).
    method
        ``"minmax"``, ``"percentile"`` (default), ``"zscore"`` or
        ``"robust_zscore"`` (MAD x 1.4826); only ``"percentile"`` for
        ``image_type="rgb"``.
    percentile
        Low and high percentile of ``"percentile"``, ``0 <= low < high <= 100``.
    clip
        ``(low, high)`` limits applied right after normalizing, before masking
        and resizing (so resizing interpolates clipped values), or None (the
        default: no clip). For example ``(0, 1)`` with ``"percentile"`` or
        ``"minmax"``.
    scope
        Pixels the parameters come from, in the scope words every MorphoBricks
        brick shares (normalization v0.9.0, Spec ADR 0011):
        ``"biological_repeat"`` (default: one repeat group: the same biological
        repeat in every condition, technical repeats merged, as the run's
        published description pairs them, ``Fov.repeat_group``), ``"fov"``
        (all Z and T planes of the source image), ``"plane"`` (one Z and T
        plane of the source image) or ``"patch"`` (the patch's own pixels).
        Per channel, except for ``image_type="rgb"``. The old word
        ``"image"`` is read as ``"fov"`` with a ``DeprecationWarning`` and never
        written. The former ``"condition"`` and ``"technical_repeat"`` scopes
        are refused.
    per_time_point
        Normalize each time point separately (adds ``t`` to the group).
    patch_region
        For ``scope="patch"``: ``"mask"`` (the patch's own label), ``"bbox"``
        (the label's bounding box) or ``"patch"`` (all patch pixels); None
        means ``"mask"`` in ``cell`` mode and ``"patch"`` otherwise.
    export_values
        What exported files hold: ``"normalized"`` (default, float32) or
        ``"raw"``: the source values, with the parameters in ``patches.csv``
        for normalizing on load (``cellpatcher.iter_exported_patches``). A
        raw patch that is resized or masked is stored as float32 raw values.
    memory_limit
        Bytes allowed for the normalized patches of eager delivery
        (``common.extract_arrays=True``); above it the run stops and suggests
        ``cellpatcher.iter_patch_arrays``, which gives one patch at a time.
    pooling
        For ``scope="biological_repeat"``: how much each condition weighs in
        its repeat group, ``"pixels"`` (default: each pixel once) or
        ``"conditions"`` (each condition equally).
    image_type
        ``"fluorescence"`` (default: each channel normalized separately) or
        ``"rgb"``: colour images of three 8- or 16-bit channels, normalized
        with StarDist's percentile method, one offset and scale from the R, G
        and B pixels pooled together (normalization brick decisions N33, N34).
        With a preprocessing manifest that records the image type, this must
        be the same type. ``"rgb"`` keeps the three channels in one patch, so
        ``extraction.split_channels`` must be False.
    partial_channels
        At a CSV scope, a channel only some planes of a fitted group have
        (images of different channel sets in one group, roadmap G1):
        ``"refuse"`` (default) refuses the group (``A_SCOPE_INCOMPLETE``);
        ``"planes_with_channel"`` is the normalization brick's explicit
        opt-in: the channel is pooled over the planes that have it, and the
        choice is recorded in ``run_config.json`` (``normalization_settings``).
        Channels are matched by ID, never by position, and never padded or
        dropped.
    """

    enabled: bool = False
    plane_histograms: str | None = None
    manifest: str | None = None
    experiment_root: str | None = None
    masks_root: str | None = None
    method: str = "percentile"
    percentile: tuple[float, float] = tuple(DEFAULT_PERCENTILE)  # the normalization brick's, defined there once
    clip: tuple[float, float] | None = None
    scope: str = "biological_repeat"
    per_time_point: bool = False
    patch_region: str | None = None
    export_values: str = "normalized"
    memory_limit: int = 4 * 1024**3
    # Appended after the earlier fields so run_config.json keeps their order.
    pooling: str = "pixels"
    image_type: str = "fluorescence"
    partial_channels: str = "refuse"

    def __post_init__(self) -> None:
        check_normalization_settings(self)
        # A JSON round trip turns the tuple into a list. The numbers were checked above (a bool, text
        # or NaN is refused), so float() only stores a valid number as a Python float: run_config.json
        # then records 1.0, not 1 or the text "1.0" of a NumPy float32 (json.dump with default=str).
        self.percentile = tuple(float(value) for value in self.percentile)
        if self.clip is not None:
            self.clip = tuple(float(value) for value in self.clip)


@dataclass(slots=True)
class MatchConfig:
    """Which masks to pair with the images.

    Images and masks are paired by the preprocessing run (its ``find_masks``,
    design v0.4 §6), so every brick reads the same pairs: a mask is a TIFF file
    ``<mask type>/<image's folders>/<image name>.tif`` or
    ``<image's folders>/<image name>_<mask type>.tif`` in the mask folder, or
    an OME-Zarr image's label image (its type is its name).

    ``mask_type`` names the mask type to use (``"cells"`` for
    ``img_cells.tif`` or ``cells/img.tif``). None (default) uses the run's only
    type, and refuses a run holding several.

    ``mask_id`` names the object set of ``mode="cell"`` in a file run by the
    **mask ID** of the run's description (``masks.<ID>``, Spec ADR 0002): the
    run's resolver selects it (``MaskRequest(mask_id, "objects",
    cell.binary_mask_policy)``) and its refusals stop the run before any read.
    None (default): the description's one mask whose source type is the mask
    type above. Given with ``mask_type``, the two must name the same mask.
    """

    mask_type: str | None = None
    mask_id: str | None = None

    def __post_init__(self) -> None:
        check_match_settings(self)


@dataclass(slots=True)
class CellPatcherConfig:
    """Top-level configuration for a CellPatcher run.

    All settings are plain dataclass fields, so the simplest way to customise a
    run is to build a config and set attributes directly — you get IDE
    autocomplete and immediate validation::

        from cellpatcher import CellPatcherConfig

        cfg = CellPatcherConfig(mode="grid")
        cfg.grid.tile_size = 64
        cfg.grid.overlap = 0.1
        cfg.common.output_dir = "./patches"
        cfg.export.enabled = True

    Settings files are loaded, modified and saved with :mod:`cellpatcher.settings`
    (Spec ADR 0011; the defaults are declared in the package's ``defaults.toml``)::

        from cellpatcher import settings as cp_settings

        settings = cp_settings.load_settings("cellpatcher.toml", mode="grid")
        settings = cp_settings.update_settings(settings, {"grid": {"tile_size": 64}})
        cfg = cp_settings.config_from_settings(settings, "grid")

    Parameters
    ----------
    mode:
        Patch strategy to use.  One of ``'cell'``, ``'random'``, ``'grid'``,
        ``'whole_fov'``.
    common:
        Shared settings (axes, output directory, array extraction).
    cell:
        Parameters for ``mode='cell'`` (cell-centred patching).
    random:
        Parameters for ``mode='random'`` (randomly sampled patches).
    grid:
        Parameters for ``mode='grid'`` (regular tiled grid).
    whole_fov:
        Parameters for ``mode='whole_fov'`` (the square cover).
    filters:
        Foreground-intensity filters applied after region generation.
    export:
        File export settings (format, metadata CSV).
    extraction:
        Array extraction settings (padding, resizing, mask application).
    matching:
        Which mask type to pair with the images (:class:`MatchConfig`);
        the pairing itself is the preprocessing brick's.
    normalization:
        Normalization with the preprocessing brick's statistics; off by
        default (:class:`NormalizationConfig`).
    """

    mode: str = "cell"
    common: CommonConfig = field(default_factory=CommonConfig)
    cell: CellConfig = field(default_factory=CellConfig)
    random: RandomConfig = field(default_factory=RandomConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    whole_fov: WholeFOVConfig = field(default_factory=WholeFOVConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    matching: MatchConfig = field(default_factory=MatchConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)

    def __post_init__(self) -> None:
        check_choice(self.mode, MODES, "mode")


RUN_CONFIG_VERSION = 2
"""The ``run_config_version`` this CellPatcher writes and reads (:mod:`cellpatcher.run_config_file`)."""


def run_config_version(data: Mapping, where: str) -> int:
    """Return the version of a config or ``run_config.json`` content, refusing one this CellPatcher cannot read.

    Raises
    ------
    ValueError
        For a ``run_config_version`` other than 2, or none.
    """
    if "run_config_version" not in data:
        raise ValueError(
            f"{where} has no run_config_version; this CellPatcher reads version {RUN_CONFIG_VERSION} only. "
            f"Add \"run_config_version\": {RUN_CONFIG_VERSION} to a config file you wrote, or write a settings "
            "file instead (cellpatcher.settings.save_settings); run the patching again for an older run."
        )
    version = data["run_config_version"]
    if type(version) is not int or version != RUN_CONFIG_VERSION:
        raise ValueError(
            f"{where} has run_config_version {version!r}; this CellPatcher reads version {RUN_CONFIG_VERSION} "
            "only. It was written by another CellPatcher version: read it with that version, or run the "
            "patching again."
        )
    return version


def config_from_dict(data: Mapping, where: str = "The config") -> CellPatcherConfig:
    """Build a config from the content of a config or ``run_config.json`` file (other keys are ignored).

    Each section is built only when present (a mode-specific save leaves others out), otherwise
    from its defaults. A key a section does not have is refused (``TypeError``).

    Raises
    ------
    ValueError
        For a version this CellPatcher cannot read (:func:`run_config_version`).
    """
    run_config_version(data, where)
    sections = {
        "common": CommonConfig,
        "cell": CellConfig,
        "random": RandomConfig,
        "grid": GridConfig,
        "whole_fov": WholeFOVConfig,
        "filters": FilterConfig,
        "export": ExportConfig,
        "extraction": ExtractionConfig,
        "matching": MatchConfig,
        "normalization": NormalizationConfig,
    }
    built = {name: kind(**data[name]) if name in data else kind() for name, kind in sections.items()}
    return CellPatcherConfig(mode=data.get("mode", "cell"), **built)


def delivery_config(data: Mapping, where: str, source: str | None = None) -> CellPatcherConfig:
    """Return the config of a ``run_config.json`` for delivering its exported patches.

    A file run's arrays are in its recorded ``preprocessing.layout``, put back into
    ``common.image_axes``/``mask_axes`` (the axes of its patches): the layout of the image at
    *source* (a patch's ``source_relative_path``) when the run recorded one per image.

    Raises
    ------
    ValueError
        If the run recorded a layout per image and *source* is not one of its images: the run's
        union of axes is not that patch's layout, so none is guessed.
    """
    config = config_from_dict(data, where)
    layout = (data.get("preprocessing") or {}).get("layout")
    if layout is not None:
        images = layout.get("images")
        if images is not None:
            if source not in images:
                raise ValueError(
                    f"{where} records each image's layout, and {source!r} is not one of its images: "
                    "the patch's axes are unknown (is its source_relative_path missing or edited?)."
                )
            layout = images[source]
        config.common.image_axes, config.common.mask_axes = layout["image"], layout["mask"]
    return config
