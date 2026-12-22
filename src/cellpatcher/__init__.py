"""CellPatcher: patch microscopy images into reproducible patch datasets.

One route: load the settings, change what you need, and patch a preprocessed run folder.

>>> from cellpatcher import load_settings, update_settings, run_folder
>>> settings = update_settings(load_settings(), {"common": {"mode": "grid"}, "grid": {"tile_size": 128}})
>>> run_folder("experiment_MorphoBricks_Preprocessing", settings=settings)  # doctest: +SKIP

``cellpatcher run`` and the notebook are wrappers of :func:`run_folder`; :func:`run_patching` takes
the same settings for arrays in memory. See ``docs/advanced/quick_start.md``.
"""

from cellpatcher.axes import axis_index, axes_dict, mapping_to_axes, move_axes, normalize_axes, require_spatial_axes
from cellpatcher.cell_scan import CellObjectRecord, CellPatchSizeSummary, scan_cell_objects, scan_cell_patch_size
from cellpatcher.config import (
    CellConfig,
    CellPatcherConfig,
    CommonConfig,
    ExportConfig,
    ExtractionConfig,
    FilterConfig,
    GridConfig,
    MatchConfig,
    NormalizationConfig,
    RandomConfig,
    WholeFOVConfig,
)
from cellpatcher.delivery import iter_exported_patches, iter_patch_arrays, load_exported_patch, patch_array
from cellpatcher.run_delivery import iter_run_patch_arrays
from cellpatcher.errors import (
    CellPatcherRefusal,
    LabelRangeError,
    SamplingExhaustedError,
    ZStackNotSupportedError,
)
from cellpatcher.file_runs import validate_image_and_mask_folders
from cellpatcher.export import (
    PatchTableError,
    export_patches,
    patch_metadata_to_rows,
    read_patch_table,
    sanitize_filename,
    save_metadata_csv,
    save_patch_array,
)
from cellpatcher.io import (
    SINGLE_BIOLOGICAL_REPEAT_LABEL,
    SINGLE_CONDITION_LABEL,
    SINGLE_TECHNICAL_REPEAT_LABEL,
    SUPPORTED_EXTENSIONS,
    ConditionRepeatFolder,
    read_array,
    read_array_shape,
    write_array,
)
from cellpatcher.entry import run_folder
from cellpatcher.settings import default_settings, load_settings, save_settings, update_settings
from cellpatcher.filters import compute_threshold, filter_regions, foreground_fraction
from cellpatcher.mask_windows import WindowedMask, windowed_foreground_counts
from cellpatcher.object_extent import CropExtent, fit_max_object_extent, max_object_extent
from cellpatcher.object_geometry import (
    ObjectBoxes,
    object_boxes,
    object_sides,
)
from cellpatcher.patch_checks import (
    PatchBoundsError,
    WindowRecord,
    check_patch_bounds,
    context_bounds,
)
from cellpatcher.patch_descriptors import check_patch_descriptors
from cellpatcher.patch_sets import (
    EmptyRegion,
    PatchDescriptor,
    PatchPlane,
    PatchSet,
    PatchSetError,
    PlaneCut,
    PlaneRefusal,
    cut_patch_set,
    cut_run_patch_sets,
    cut_sets,
    fit_patch_side,
    object_mask_refusal,
)
from cellpatcher.pipeline import RUN_CONFIG_FILENAME, PatchingResult, run_patching
from cellpatcher.preprocess import (
    PreparedPlane,
    PreparedPlanePair,
    iter_cell_planes_for_patching,
    iter_image_planes_for_patching,
    prepare_image_for_patching,
    prepare_labels_for_cell_patching,
    project_axis,
    repeat_to_rgb,
    select_axis_index,
)
from cellpatcher.resize import normalize_output_size, resize_patch, resize_patches
from cellpatcher.run_open import load_plane_statistics
from cellpatcher.statistics import (
    PlaneStatistics,
    PreprocessingCheckError,
    PreprocessingUnavailableError,
    SourcePlane,
    check_images,
    check_planes,
)
from cellpatcher.strategies import (
    CellSegmentationStrategy,
    GridStrategy,
    RandomPatchStrategy,
    WholeFOVStrategy,
)
from cellpatcher.types import PatchRegion

__version__ = "0.12.0"

__all__ = [
    "PatchRegion",
    "CellPatcherConfig",
    "CommonConfig",
    "CellConfig",
    "RandomConfig",
    "GridConfig",
    "WholeFOVConfig",
    "MatchConfig",
    "NormalizationConfig",
    "FilterConfig",
    "ExportConfig",
    "ExtractionConfig",
    "PatchingResult",
    "CellPatcherRefusal",
    "SamplingExhaustedError",
    "LabelRangeError",
    "ZStackNotSupportedError",
    "run_patching",
    "run_folder",
    "default_settings",
    "load_settings",
    "update_settings",
    "save_settings",
    "RUN_CONFIG_FILENAME",
    "SUPPORTED_EXTENSIONS",
    "read_array",
    "write_array",
    "read_array_shape",
    "validate_image_and_mask_folders",
    "ConditionRepeatFolder",
    "SINGLE_CONDITION_LABEL",
    "SINGLE_BIOLOGICAL_REPEAT_LABEL",
    "SINGLE_TECHNICAL_REPEAT_LABEL",
    "sanitize_filename",
    "patch_metadata_to_rows",
    "read_patch_table",
    "PatchTableError",
    "save_metadata_csv",
    "save_patch_array",
    "export_patches",
    "iter_patch_arrays",
    "iter_run_patch_arrays",
    "patch_array",
    "iter_exported_patches",
    "load_exported_patch",
    "compute_threshold",
    "foreground_fraction",
    "filter_regions",
    "normalize_output_size",
    "resize_patch",
    "resize_patches",
    "normalize_axes",
    "axis_index",
    "axes_dict",
    "require_spatial_axes",
    "move_axes",
    "mapping_to_axes",
    "WholeFOVStrategy",
    "GridStrategy",
    "CellSegmentationStrategy",
    "RandomPatchStrategy",
    "CellObjectRecord",
    "CellPatchSizeSummary",
    "scan_cell_objects",
    "scan_cell_patch_size",
    "ObjectBoxes",
    "object_boxes",
    "object_sides",
    # The entry on a validated run folder (Spec ADR 0007).
    # Run-level crop extent and patch sets (Spec ADR 0012 FP3, FP4), moved from MorphoFeature.
    "CropExtent",
    "max_object_extent",
    "fit_max_object_extent",
    "PatchSet",
    "PatchDescriptor",
    "PatchPlane",
    "PatchSetError",
    "PlaneRefusal",
    "EmptyRegion",
    "PlaneCut",
    "cut_patch_set",
    "cut_sets",
    "object_mask_refusal",
    "fit_patch_side",
    "cut_run_patch_sets",
    "PatchBoundsError",
    "check_patch_bounds",
    "check_patch_descriptors",
    "WindowRecord",
    "context_bounds",
    "WindowedMask",
    "windowed_foreground_counts",
    "repeat_to_rgb",
    "select_axis_index",
    "project_axis",
    "prepare_image_for_patching",
    "prepare_labels_for_cell_patching",
    "PreparedPlane",
    "PreparedPlanePair",
    "iter_image_planes_for_patching",
    "iter_cell_planes_for_patching",
    "PlaneStatistics",
    "PreprocessingCheckError",
    "PreprocessingUnavailableError",
    "SourcePlane",
    "check_images",
    "check_planes",
    "load_plane_statistics",
]
