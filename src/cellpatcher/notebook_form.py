"""The settings form of the CellPatcher notebook: widgets in, the settings out (layer: ui).

The form starts from :func:`cellpatcher.settings.default_settings` and each control changes one
setting (:meth:`SettingsForm.settings`, ``update_settings``): the settings the command line reads
from its file. Nothing is computed here. Needs the ``notebook`` extra (``ipywidgets``) and the
preprocessing brick's ``notebook_style``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import ipywidgets as widgets
from morphobricks_preprocessing import notebook_style as style

from cellpatcher.config import CellPatcherConfig
from cellpatcher.notebook_session import RunSummary
from cellpatcher.run_request import PARENT_LABELS_AS_AREA, PARENT_LABELS_AS_AREA_MESSAGE

MODES = (
    ("Cell: one patch per segmented object", "cell"),
    ("Grid: regular tiles", "grid"),
    ("Random: patches at random positions", "random"),
    ("Whole FOV: one patch per image", "whole_fov"),
)
# "auto" is the entry's: one size fitted to the run's largest kept object (Spec ADR 0012 FP3), as on
# the command line. The dataset statistics come from the object scan and are passed as a fixed size.
CELL_SIZES = (
    ("Auto: fits the largest object of the run", "auto"),
    ("Fixed size", "fixed"),
    ("95th percentile of the dataset", "p95"),
    ("90th percentile of the dataset", "p90"),
    ("Median object of the dataset", "median"),
)
PLANE_POLICIES = (
    ("Keep all planes in each patch", "keep"),
    ("One patch per plane", "all"),
    ("First plane", "first"),
    ("One plane (index below)", "select"),
)
# The shared scope words (normalization v0.9.0); the default is NormalizationConfig's.
SCOPES = (
    ("Biological repeat: the repeat group across conditions", "biological_repeat"),
    ("FOV: all planes of the patch's image", "fov"),
    ("Plane: the patch's own Z and T plane of its image", "plane"),
    ("Patch: each patch's own pixels", "patch"),
)
METHODS = (
    ("Percentile range", "percentile"),
    ("Min-max", "minmax"),
    ("Z-score", "zscore"),
    ("Robust z-score", "robust_zscore"),
)
FILE_FORMATS = (("TIFF (.tif)", "tif"), ("NumPy (.npy)", "npy"))
WIDE = {"description_width": "200px"}
FIXED_SIZE = 64
"""The fixed cell patch size the form starts at (the setting's default is "auto")."""


def _defaults() -> dict:
    """Return CellPatcher's defaults (``defaults.toml``), the values the form starts at."""
    from cellpatcher.settings import default_settings

    return default_settings()


def _int(description: str, value: int, minimum: int = 0) -> widgets.BoundedIntText:
    """Return a whole-number box with a wide label."""
    return widgets.BoundedIntText(value=value, min=minimum, max=10**9, description=description, style=WIDE)


def _float(description: str, value: float, maximum: float = 10**12) -> widgets.BoundedFloatText:
    """Return a number box with a wide label."""
    return widgets.BoundedFloatText(value=value, min=0, max=maximum, description=description, style=WIDE)


def _choice(description: str, options: tuple, value: str) -> widgets.Dropdown:
    """Return a dropdown of ``(label, value)`` options with a wide label."""
    return widgets.Dropdown(options=options, value=value, description=description, style=WIDE)


def _check(description: str, value: bool = False) -> widgets.Checkbox:
    """Return a checkbox that keeps its whole label."""
    return widgets.Checkbox(value=value, description=description, indent=False)


def conversion_text(record: dict) -> str:
    """Return one recorded mask conversion as a sentence: its mask ID, conversion, connectivity and labeller."""
    if record["conversion"] == PARENT_LABELS_AS_AREA:
        return PARENT_LABELS_AS_AREA_MESSAGE.format(mask_id=record["mask_id"])
    return (
        f"{record['mask_id']!r}: converted to objects by {record['conversion']} "
        f"(connectivity {record['connectivity']}, labeller {record['labeller']})"
    )


def conversions_html(records: tuple[dict, ...]) -> str:
    """Return the recorded mask conversions of a file run as read-only text, or ``""`` without one."""
    if not records:
        return ""
    lines = [conversion_text(record) for record in records]
    return style.status("info", "Recorded by the preprocessing run (read-only)", [
        *lines, "Decided by the run's description and request, not by a setting here; run_config.json "
        "records it under mask_conversions.",
    ])


@dataclass
class CellControls:
    """The ``cell`` mode settings."""

    size: widgets.Dropdown
    fixed: widgets.BoundedIntText
    keep_border: widgets.Checkbox
    min_area: widgets.BoundedIntText
    max_area: widgets.BoundedIntText
    apply_mask: widgets.Checkbox

    @classmethod
    def build(cls) -> CellControls:
        """Return the controls at CellPatcher's defaults (``defaults.toml``)."""
        cell = _defaults()["cell"]
        return cls(
            size=_choice("Patch size", CELL_SIZES, cell["patch_size"]),
            fixed=_int("Fixed size (pixels)", FIXED_SIZE, 1),
            keep_border=_check("Keep objects touching the image border", _defaults()["common"]["keep_border_objects"]),
            min_area=_int("Minimum object area (px)", cell["min_area"], 1),
            max_area=_int("Maximum object area (px, 0: none)", 0),
            apply_mask=_check("Blank the pixels outside the object (apply mask)"),
        )

    def controls(self) -> list[widgets.Widget]:
        """Return the controls in display order."""
        return [self.size, self.fixed, self.keep_border, self.min_area, self.max_area, self.apply_mask]

    def settings(self, dataset_size: Callable[[str], int | str]) -> dict:
        """Return the ``[cell]`` settings; *dataset_size* gives a dataset statistic's size (``"auto"``: none yet).

        The border box is ``common.keep_border_objects`` (:meth:`keep_border_objects`).
        """
        choice = self.size.value
        size: int | str = choice if choice == "auto" else self.fixed.value
        if choice not in {"auto", "fixed"}:
            size = dataset_size(choice)
        return {
            "patch_size": size,
            "min_area": self.min_area.value,
            "max_area": self.max_area.value or None,
            "apply_mask": self.apply_mask.value,
        }

    def keep_border_objects(self) -> bool:
        """Return the border box: ``common.keep_border_objects`` (Spec ADR 0013), used in cell mode."""
        return bool(self.keep_border.value)


@dataclass
class PlaneControls:
    """The T plane policy (shown when the run's images have time points; Z stacks are refused, issue #83)."""

    t_policy: widgets.Dropdown
    t_index: widgets.BoundedIntText

    @classmethod
    def build(cls) -> PlaneControls:
        """Return the controls at CellPatcher's defaults (``defaults.toml``)."""
        return cls(
            t_policy=_choice("T (time) points", PLANE_POLICIES, _defaults()["common"]["t_policy"]),
            t_index=_int("Time point index", 0),
        )

    def show_for(self, layout: str) -> None:
        """Show the controls when the axes *layout* has time points."""
        for control in (self.t_policy, self.t_index):
            style.set_visible(control, "T" in layout)

    def settings(self, summary: RunSummary) -> dict:
        """Return the time settings of ``common`` (the run's time points)."""
        return {
            "t_policy": self.t_policy.value if "T" in summary.layout else "keep",
            "t_index": self.t_index.value if self.t_policy.value == "select" else None,
        }


@dataclass
class NormalizationControls:
    """The normalization settings (off by default)."""

    enabled: widgets.Checkbox
    scope: widgets.Dropdown
    method: widgets.Dropdown
    low: widgets.BoundedFloatText
    high: widgets.BoundedFloatText
    per_time_point: widgets.Checkbox
    raw: widgets.Checkbox

    @classmethod
    def build(cls) -> NormalizationControls:
        """Return the controls at CellPatcher's defaults (``defaults.toml``)."""
        defaults = _defaults()["common"]["normalization"]
        return cls(
            enabled=_check("Normalize the patches", defaults["enabled"]),
            scope=_choice("Statistics from", SCOPES, defaults["scope"]),
            method=_choice("Method", METHODS, defaults["method"]),
            low=_float("Low percentile", defaults["percentile"][0], 100),
            high=_float("High percentile", defaults["percentile"][1], 100),
            per_time_point=_check("Normalize each time point separately"),
            raw=_check("Export the raw values (parameters in patches.csv)"),
        )

    def controls(self) -> list[widgets.Widget]:
        """Return the controls in display order."""
        return [self.enabled, self.scope, self.method, self.low, self.high, self.per_time_point, self.raw]

    def settings(self, summary: RunSummary) -> dict:
        """Return the normalization settings (the run's own statistics); off: the defaults."""
        if not self.enabled.value:
            return {}
        return {
            "enabled": True,
            "scope": self.scope.value,
            "method": self.method.value,
            "percentile": [self.low.value, self.high.value],
            "per_time_point": self.per_time_point.value,
            "export_values": "raw" if self.raw.value else "normalized",
            "image_type": summary.image_type,
        }


@dataclass
class SettingsForm:
    """Every setting of a run, as widgets, and the ``CellPatcherConfig`` they give."""

    mode: widgets.Dropdown
    mask_type: widgets.Dropdown
    conversions: widgets.HTML
    cell: CellControls
    grid_size: widgets.BoundedIntText
    grid_overlap: widgets.BoundedFloatText
    grid_partial: widgets.Checkbox
    random_size: widgets.BoundedIntText
    random_count: widgets.BoundedIntText
    random_seed: widgets.BoundedIntText
    random_masks: widgets.Checkbox
    planes: PlaneControls
    min_mean: widgets.BoundedFloatText
    output_size: widgets.BoundedIntText
    pad: widgets.Checkbox
    channels: widgets.SelectMultiple
    normalization: NormalizationControls
    file_format: widgets.Dropdown

    @classmethod
    def build(cls) -> SettingsForm:
        """Return the form at CellPatcher's defaults (``defaults.toml``; the mode starts at cell)."""
        defaults = _defaults()
        grid, random, export = defaults["grid"], defaults["random"], defaults["common"]["export"]
        return cls(
            mode=_choice("Patching strategy", MODES, "cell"),
            mask_type=widgets.Dropdown(options=[], description="Mask type", style=WIDE),
            conversions=widgets.HTML(),
            cell=CellControls.build(),
            grid_size=_int("Tile size (pixels)", grid["tile_size"], 1),
            grid_overlap=_float("Overlap (fraction, 0 to <1)", grid["overlap"], 0.99),
            grid_partial=_check("Keep partial tiles at the edges", grid["include_partial"]),
            random_size=_int("Patch size (pixels)", random["patch_size"], 1),
            random_count=_int("Patches per image", random["n_patches"], 1),
            random_seed=_int("Seed (reproducible sampling)", random["seed"]),
            random_masks=_check("Sample only inside the masks"),
            planes=PlaneControls.build(),
            min_mean=_float("Minimum mean intensity (0: off)", 0.0),
            output_size=_int("Resize patches to (pixels, 0: no)", 0),
            pad=_check("Pad patches crossing the image edge to full size"),
            channels=widgets.SelectMultiple(options=[], description="Split channels", style=WIDE),
            normalization=NormalizationControls.build(),
            file_format=_choice("Patch files", FILE_FORMATS, export["image_format"]),
        )

    def set_run(self, summary: RunSummary) -> None:
        """Offer the run's mask types, channels and plane axes."""
        self.mask_type.options = list(summary.mask_types)
        # Never chosen for the user among several: the run refuses an ambiguous mask type, as the core does.
        self.mask_type.value = summary.mask_types[0] if len(summary.mask_types) == 1 else None
        self.channels.options = list(summary.channels)  # canonical channel IDs: chosen by ID, never by position
        self.channels.value = ()
        self.planes.show_for(summary.layout)

    def show_conversions(self, records: tuple[dict, ...]) -> None:
        """Show a file run's recorded mask conversions read-only, or nothing without one (Spec ADR 0005 BM13).

        *records* are the resolver's ``mask_conversions`` as the run recorded them. The text is
        an ``HTML`` widget, not a control: the conversion is decided once, by the preprocessing
        run's resolver (BM2), and the form offers no binary-mask setting.
        """
        self.conversions.value = conversions_html(records)
        style.set_visible(self.conversions, bool(records))

    def mode_widgets(self) -> dict[str, list[widgets.Widget]]:
        """Return the controls shown only in each mode."""
        return {
            "cell": self.cell.controls(),
            "grid": [self.grid_size, self.grid_overlap, self.grid_partial],
            "random": [self.random_size, self.random_count, self.random_seed, self.random_masks],
            "whole_fov": [],
        }

    def uses_masks(self) -> bool:
        """Return whether the form asks for a mask type: cell mode, and random mode with its box ticked.

        Only which settings the form passes on; whether a run reads masks is decided from the
        config, by :func:`cellpatcher.run_request.masks_used`.
        """
        return self.mode.value == "cell" or (self.mode.value == "random" and self.random_masks.value)

    def _asked_mask_type(self, summary: RunSummary) -> str | None:
        """Return the mask type to pass on; refuse random mode's ticked box without one (issue #162).

        Random mode samples the whole image when no setting asks for a mask, so passing None on
        would ignore the box. Cell mode always reads masks: the run itself refuses an unclear type.
        """
        if not self.uses_masks():
            return None
        if self.mode.value == "random" and self.mask_type.value is None:
            box = f'"{self.random_masks.description}"'
            if summary.mask_types:
                types = ", ".join(summary.mask_types)
                raise ValueError(f"{box} is ticked: choose the Mask type ({types}), or untick it.")
            raise ValueError(f"{box} is ticked, but the preprocessing run recorded no masks: untick it.")
        return self.mask_type.value

    def settings(self, summary: RunSummary, dataset_size: Callable[[str], int | str]) -> dict:
        """Return the settings: :func:`~cellpatcher.settings.default_settings` changed by every control.

        Raises
        ------
        ValueError
            From the settings' own checks (for example a minimum area above the maximum), or random
            mode's mask box is ticked and no mask type is chosen.
        """
        from cellpatcher.settings import update_settings

        mode = self.mode.value
        changes = {
            "common": {
                "mode": mode,
                "keep_border_objects": self.cell.keep_border_objects(),
                **self.planes.settings(summary),
                "filters": {"min_mean_intensity": self.min_mean.value or None},
                "extraction": {
                    "output_size": self.output_size.value or None,
                    "pad_mode": "constant" if self.pad.value else "clip",
                    "split_channels": list(self.channels.value) or False,
                },
                "export": {"image_format": self.file_format.value},
                "matching": {"mask_type": self._asked_mask_type(summary)},
                "normalization": self.normalization.settings(summary),
            },
            "cell": self.cell.settings(dataset_size),
            "grid": {"tile_size": self.grid_size.value, "overlap": self.grid_overlap.value,
                     "include_partial": self.grid_partial.value},
            "random": {"patch_size": self.random_size.value, "n_patches": self.random_count.value,
                       "seed": self.random_seed.value},
        }
        return update_settings(_defaults(), changes)

    def config(self, summary: RunSummary, dataset_size: Callable[[str], int | str]) -> CellPatcherConfig:
        """Return the :class:`~cellpatcher.CellPatcherConfig` of :meth:`settings`."""
        from cellpatcher.settings import config_from_settings

        return config_from_settings(self.settings(summary, dataset_size))
