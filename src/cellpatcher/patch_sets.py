"""Named patch sets, cut once per FOV plane (Spec ADR 0012 FP4).

A patch set is a named way to cut a plane into patches; every brick measuring a set gets the same
rectangles and patch IDs. Moved from MorphoFeature's ``patch_sets.py`` (its decision D84), with
the same behaviour: :class:`PatchSet`, :class:`PatchDescriptor`, the per-plane cut
(:func:`cut_patch_set`, :func:`cut_sets`), the layer-0 plane refusals (:class:`PlaneRefusal`) and
the empty sampling region (:class:`EmptyRegion`). MorphoFeature keeps the parsing of its run
file's ``patch_sets:`` (the keys, the set names and their refusals), which builds a
:class:`PatchSet`; a brick alone cuts a named set from a run folder with
:func:`cut_run_patch_sets` (ADR 0012 modelling choice 7). The modes are CellPatcher's own:

- ``grid``: square tiles of ``side``; ``include_partial`` adds the clipped edge tiles only
  (``partial_mode="clipped"``), never a full tile flush with the far edge, so the tiles partition
  the plane and no pixel is in two tiles;
- ``random``: ``n`` squares of ``side``, ``seed`` and ``seed_scope`` (``position``, the default,
  or ``plane``; never per channel), optionally a ``sampling_mask`` with ``min_mask_fraction``.
  Sampling is **with replacement**: a rectangle drawn twice is two patches (distinct
  ``patch_id``);
- ``cell``: one square of ``side`` per object of ``object_set``, centred on its box; ``side`` is a
  number or ``"fitted"`` (:func:`fit_patch_side`: the run's largest interior object). The object
  filters are fixed: no border exclusion (the caller applies the border rule), no area filter;
- ``whole_fov``: one region; ``squares`` also cuts the square cover, the derived set
  ``<name>_squares`` (mode ``whole_fov_square``).

The plane's FOV key goes to the cut as its own fields (``position_id`` verbatim, the condition and
repeats as labels, a cell set's object set), and every region's stamped fields are checked against
the plane; ``patch_id`` is never parsed. A side larger than the plane for ``random`` or full-tile
``grid`` is the plane's layer-0 refusal ``side_exceeds_fov``, not an error of the run. A sampling
mask without foreground is an empty region (Spec ADR 0005 BM8): no patch, ``empty_region``, the
plane's other sets still cut. The other layer-0 refusals are ``mask_missing``, ``sampling_exhausted``
(no ``n`` squares reach ``min_mask_fraction``) and ``label_out_of_range`` (an object mask holding a
label outside 0 to the int32 maximum); any other error stops the run.

``min_mask_fraction`` left out keeps a draw that touches the sampling mask (the any-overlap rule);
``0`` means the sampling mask removes nothing; above 0, a draw is kept when at least that share of
it is mask. It is forwarded only when set, never as a default 0.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from cellpatcher.config import CellConfig, CellPatcherConfig, CommonConfig, GridConfig, RandomConfig, WholeFOVConfig
from cellpatcher.errors import LabelRangeError, SamplingExhaustedError
from cellpatcher.object_extent import max_object_extent, plane_text, run_plane
from cellpatcher.strategies.cell import CellSegmentationStrategy

if TYPE_CHECKING:
    from morphobricks_preprocessing.run_inputs import RunInputs

MODES = ("grid", "random", "cell", "whole_fov")
SEED_SCOPES = ("position", "plane")
SQUARES = "_squares"
FITTED = "fitted"
LABEL_OUT_OF_RANGE = "label_out_of_range"
MASK_MISSING = "mask_missing"
SIDE_EXCEEDS_FOV = "side_exceeds_fov"
SAMPLING_EXHAUSTED = "sampling_exhausted"
EMPTY_REGION = "empty_region"
"""Spec ADR 0005 BM8's one reason for an empty region (normalization's ``EMPTY_REGION``)."""
FIELDS = {
    "grid": frozenset({"mode", "side", "include_partial"}),
    "random": frozenset({"mode", "side", "n", "seed", "seed_scope", "sampling_mask", "min_mask_fraction"}),
    "cell": frozenset({"mode", "side", "object_set"}),
    "whole_fov": frozenset({"mode", "squares"}),
}
"""The settings of a patch set of each mode (``name`` aside)."""


class PatchSetError(ValueError):
    """A patch set that cannot be built or cut as given (a contradiction, not a plane's refusal)."""


class PlaneRefusal(RuntimeError):
    """A patch set cannot be cut on one plane; ``reason`` is its layer-0 reason."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class EmptyRegion(RuntimeError):
    """A patch set sampled inside an empty region has no patch on this plane (BM8).

    Not a refusal: the set is cut with no patch, the plane is listed with ``empty_region``
    (:data:`EMPTY_REGION`) and its other sets are cut.
    """

    reason = EMPTY_REGION


@dataclass(frozen=True)
class PatchSet:
    """One named patch set (see the module docstring).

    ``min_mask_fraction`` is None unless set (in [0, 1]): the any-overlap rule then holds; ``0``
    means the sampling mask removes nothing.
    """

    name: str
    mode: str
    side: int | str | None = None
    include_partial: bool = False
    n: int | None = None
    seed: int | None = None
    seed_scope: str = "position"
    sampling_mask: str | None = None
    min_mask_fraction: float | None = None
    object_set: str | None = None
    squares: bool = False

    def __post_init__(self) -> None:
        """Refuse a mode CellPatcher has not, and mask fields that contradict each other.

        Raises
        ------
        PatchSetError
            A mode not in :data:`MODES`; a sampling mask that is not a name; a
            ``min_mask_fraction`` that is not a real number in [0, 1] (never a boolean or text) or
            given without a ``sampling_mask``; mask fields on a set that is not ``random``.
        """
        if self.mode not in MODES:
            raise PatchSetError(f"patch set {self.name!r}: mode {self.mode!r} is not one of {list(MODES)}")
        if self.sampling_mask is not None and (not isinstance(self.sampling_mask, str) or not self.sampling_mask):
            raise PatchSetError(f"patch set {self.name!r}: sampling_mask must be a mask name or None")
        fraction = self.min_mask_fraction
        valid = isinstance(fraction, int | float) and not isinstance(fraction, bool)
        if fraction is not None and not (valid and 0 <= fraction <= 1):
            raise PatchSetError(f"patch set {self.name!r}: min_mask_fraction must be in [0, 1]")
        if fraction is not None and self.sampling_mask is None:
            raise PatchSetError(f"patch set {self.name!r}: min_mask_fraction needs a sampling_mask")
        if self.mode != "random" and (self.sampling_mask is not None or fraction is not None):
            raise PatchSetError(
                f"patch set {self.name!r} ({self.mode}): sampling_mask and min_mask_fraction belong to random sets"
            )

    def modes(self) -> dict[str, str]:
        """Return set name -> the mode of its patches (``whole_fov_square`` for the cover)."""
        modes = {self.name: self.mode}
        if self.squares:
            modes[self.name + SQUARES] = "whole_fov_square"
        return modes

    @property
    def set_names(self) -> tuple[str, ...]:
        """The sets this entry cuts: itself, and ``<name>_squares`` for a square cover."""
        return (self.name, self.name + SQUARES) if self.squares else (self.name,)

    def plain(self) -> dict[str, object]:
        """Return the entry as JSON data (for a run record and cache keys)."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if key in FIELDS[self.mode] | {"name"} and value is not None
        }


@dataclass(frozen=True)
class PatchDescriptor:
    """One patch as every brick receives it: no pixels, only where it is and what it is.

    ``bounds`` and ``requested_bounds`` are ``(y0, y1, x0, x1)``, half-open; the patch is clipped
    exactly when they differ.
    """

    patch_set: str
    patch_id: str
    mode: str
    bounds: tuple[int, int, int, int]
    requested_bounds: tuple[int, int, int, int]
    patch_touches_image_border: bool
    object_touches_image_border: bool | None = None
    object_set: str | None = None
    label_id: int | None = None
    parent_id: str | None = None
    mask_fractions: Mapping[str, float] = field(default_factory=dict)

    @property
    def clipped(self) -> bool:
        """Whether the patch is cut by the image edge (``requested_bounds != bounds``)."""
        return self.requested_bounds != self.bounds

    def plain(self) -> dict[str, object]:
        """Return the descriptor as plain data."""
        data = dict(self.__dict__)
        data["bounds"], data["requested_bounds"] = list(self.bounds), list(self.requested_bounds)
        data["mask_fractions"] = dict(self.mask_fractions)
        return data


@dataclass(frozen=True)
class PatchPlane:
    """What a cut reads of one plane: its FOV key, ``t``, ``z``, its Y/X shape and the masks it names.

    ``masks`` maps a mask name to its plane: an object set's labels, or a region (a sampling or
    fraction mask) as stored, or CellPatcher's :class:`~cellpatcher.WindowedMask` for a region
    read by windows only (never read whole). A region is checked by normalization's
    ``check_region`` when the cut uses it. ``t`` and ``z`` are None for an axis the image lacks.
    """

    condition: str
    biological_repeat: str
    technical_repeat: str
    position_id: str
    t: int | None
    z: int | None
    shape: tuple[int, int]
    masks: Mapping[str, object] = field(default_factory=dict)
    text: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", (int(self.shape[0]), int(self.shape[1])))
        object.__setattr__(self, "masks", MappingProxyType(dict(self.masks)))
        if not self.text:
            object.__setattr__(self, "text", "/".join(self.key))

    @property
    def key(self) -> tuple[str, str, str, str]:
        """The FOV key: condition, biological repeat, technical repeat, position."""
        return self.condition, self.biological_repeat, self.technical_repeat, self.position_id

    def __str__(self) -> str:
        return self.text


def _region(plane: PatchPlane, name: str) -> object:
    """Return a region mask as the cut takes it: normalization's ``check_region`` boolean, or a ``WindowedMask``."""
    from morphobricks_normalization.regions import check_region

    from cellpatcher.mask_windows import WindowedMask

    mask = plane.masks[name]
    return mask if isinstance(mask, WindowedMask) else check_region(mask, plane.shape, name=name)


def _mask_fraction(patch_set: PatchSet) -> dict[str, float]:
    """Return ``min_mask_fraction`` only when the set gives one (an unset one is never forwarded as 0)."""
    fraction = patch_set.min_mask_fraction
    return {} if fraction is None else {"min_mask_fraction": fraction}


def _config(patch_set: PatchSet, side: int | None, plane: PatchPlane) -> CellPatcherConfig:
    """Return the configuration that cuts ``patch_set`` on ``plane``, its FOV key as CellPatcher's own fields."""
    config = CellPatcherConfig(mode=patch_set.mode)
    config.common = CommonConfig(
        image_axes="YX",
        mask_axes="YX",
        condition=plane.condition,
        biological_repeat=plane.biological_repeat,
        technical_repeat=plane.technical_repeat,
        object_set=patch_set.object_set if patch_set.mode == "cell" else None,
    )
    if patch_set.mode == "grid":
        # Clipped edge tiles only: the default "flush" adds overlapping full tiles at the far edge.
        partial = {"partial_mode": "clipped"} if patch_set.include_partial else {}
        config.grid = GridConfig(tile_size=side, include_partial=patch_set.include_partial, **partial)
    elif patch_set.mode == "random":
        config.random = RandomConfig(
            patch_size=side,
            n_patches=patch_set.n,
            seed=patch_set.seed,
            seed_scope=patch_set.seed_scope,
            **_mask_fraction(patch_set),
        )
    elif patch_set.mode == "cell":
        config.cell = CellConfig(patch_size=side, exclude_border=False, min_area=1, max_area=None)
    else:
        config.whole_fov = WholeFOVConfig(square_cover=patch_set.squares)
    return config


def _descriptor(patch_set: PatchSet, region: object) -> PatchDescriptor:
    """Return the descriptor of one region."""
    name = patch_set.name + SQUARES if region.mode == "whole_fov_square" else patch_set.name
    requested = (region.requested_y0, region.requested_y1, region.requested_x0, region.requested_x1)
    cell = region.mode == "cell"
    return PatchDescriptor(
        patch_set=name,
        patch_id=region.patch_id,
        mode=region.mode,
        bounds=(region.y0, region.y1, region.x0, region.x1),
        requested_bounds=requested,
        patch_touches_image_border=bool(region.patch_touches_image_border),
        object_touches_image_border=bool(region.object_touches_image_border) if cell else None,
        object_set=patch_set.object_set if cell else None,
        label_id=int(region.label_id) if cell else None,
        parent_id=region.parent_id,
        mask_fractions=dict(region.mask_fractions or {}),
    )


def _check_plane(region: object, patch_set: PatchSet, plane: PatchPlane) -> None:
    """Refuse a region whose identity fields are not this plane's (``patch_id`` is never parsed)."""
    expected = {
        "condition": plane.condition,
        "biological_repeat": plane.biological_repeat,
        "technical_repeat": plane.technical_repeat,
        "position_id": plane.position_id,
        "t": plane.t,
        "z0": plane.z,
    }
    if region.mode == "cell":
        expected["object_set"] = patch_set.object_set
    found = {name: getattr(region, name, None) for name in expected}
    if found != expected:
        wrong = {name: found[name] for name in expected if found[name] != expected[name]}
        raise PatchSetError(f"patch {region.patch_id!r} is not a patch of {plane} in set {patch_set.name!r}: {wrong}")


def object_mask_refusal(mask: object) -> str | None:
    """Return ``label_out_of_range`` if the cell cut will refuse this object mask, else None.

    The cut's own label check (``CellSegmentationStrategy.object_labels``), so a plane the cut will
    refuse does not set a fitted side; any other error of that check is raised, as at the cut.
    """
    strategy = CellSegmentationStrategy(CellConfig())
    try:
        strategy.object_labels(np.asarray(mask))
    except LabelRangeError:
        return LABEL_OUT_OF_RANGE
    return None


def _empty(patch_set: PatchSet, plane: PatchPlane) -> EmptyRegion:
    """Return the set's :class:`EmptyRegion` on this plane (Spec ADR 0005 BM8)."""
    mask = patch_set.sampling_mask
    return EmptyRegion(f"{EMPTY_REGION}: {patch_set.name}: sampling mask {mask!r} is empty in {plane}")


def _refuse_plane(patch_set: PatchSet, plane: PatchPlane, side: int, fraction_masks: Sequence[str]) -> None:
    """Refuse the plane for a mask the set needs that it lacks, or a side larger than it."""
    needed = [patch_set.sampling_mask, patch_set.object_set, *fraction_masks]
    absent = sorted({name for name in needed if name is not None} - set(plane.masks))
    if absent:
        raise PlaneRefusal(MASK_MISSING, f"{patch_set.name}: no mask {absent} in {plane}")
    full = patch_set.mode == "random" or (patch_set.mode == "grid" and not patch_set.include_partial)
    if full and side > min(plane.shape):
        raise PlaneRefusal(SIDE_EXCEEDS_FOV, f"{patch_set.name}: side {side} > plane {plane.shape}")


def cut_patch_set(
    patch_set: PatchSet,
    plane: PatchPlane,
    *,
    fraction_masks: Sequence[str] = (),
    side: int | None = None,
) -> dict[str, tuple[PatchDescriptor, ...]]:
    """Cut one patch set on one plane.

    Parameters
    ----------
    patch_set
        The set.
    plane
        The plane: its Y/X shape and its masks (sampling, object and fraction masks).
    fraction_masks
        Names of the plane's masks whose share each patch reports (``mask_fractions``).
    side
        The side to cut with: the set's own, or the fitted side of a ``side: fitted`` set.

    Returns
    -------
    dict
        Set name -> its descriptors (``<name>_squares`` too for a square cover).

    Raises
    ------
    PlaneRefusal
        ``mask_missing``, ``side_exceeds_fov``, ``sampling_exhausted`` or ``label_out_of_range``.
    EmptyRegion
        For a sampling mask without foreground (Spec ADR 0005 BM8): no patch, not a refusal.
    PatchSetError
        A ``side: fitted`` set cut without its side, or a region whose fields name another plane.
    RegionMaskError
        normalization's ``MASK_REGION_INVALID`` for a sampling or fraction mask that is not a region.
    """
    from cellpatcher.pipeline import run_patching

    side = patch_set.side if side is None else side
    if side == FITTED or side is None and patch_set.mode != "whole_fov":
        raise PatchSetError(f"{patch_set.name}: fit the side first (fit_patch_side)")
    _refuse_plane(patch_set, plane, side, fraction_masks)
    masks = None
    if patch_set.mode == "cell":
        masks = [np.asarray(plane.masks[patch_set.object_set])]
    elif patch_set.sampling_mask is not None:
        masks = [_region(plane, patch_set.sampling_mask)]
        if patch_set.min_mask_fraction == 0 and not masks[0].any():
            raise _empty(patch_set, plane)  # a fraction of 0 excludes nothing: the cut would draw
    metadata = {"position_id": plane.position_id, "t": plane.t, "z": plane.z}
    try:
        result = run_patching(
            images=[np.broadcast_to(np.uint8(0), plane.shape)],  # only the shape: no array is extracted
            masks=masks,
            config=_config(patch_set, side, plane),
            image_metadata=[{key: value for key, value in metadata.items() if value is not None}],
            fraction_masks=[{name: _region(plane, name) for name in fraction_masks}],
        )
    except SamplingExhaustedError as error:
        raise PlaneRefusal(SAMPLING_EXHAUSTED, f"{patch_set.name}: {error}") from error
    except LabelRangeError as error:  # never wrapped or relabelled
        raise PlaneRefusal(LABEL_OUT_OF_RANGE, f"{patch_set.name}: {error}") from error
    if any(getattr(record, "n_empty_region_planes", 0) for record in result.image_records):
        raise _empty(patch_set, plane)
    cut: dict[str, list[PatchDescriptor]] = {name: [] for name in patch_set.set_names}
    for region in result.patches:
        _check_plane(region, patch_set, plane)
        descriptor = _descriptor(patch_set, region)
        cut[descriptor.patch_set].append(descriptor)
    return {name: tuple(items) for name, items in cut.items()}


def cut_sets(
    sets: Sequence[PatchSet],
    plane: PatchPlane,
    fractions: Mapping[str, Sequence[str]],
    sides: Mapping[str, int],
) -> tuple[dict, dict[str, str], list[str]]:
    """Cut every set on one plane: set -> descriptors; set -> layer-0 reason if not cut; notes.

    ``fractions`` are each set's fraction masks; one absent from the plane is left out (it refuses
    only the caller's uses of it), a missing sampling mask refuses the set (``mask_missing``). The
    notes name each set sampled in an empty region, cut with no patch (Spec ADR 0005 BM8).

    Raises
    ------
    PatchSetError
        A ``side: fitted`` set whose side is not in ``sides``, or as :func:`cut_patch_set`.
    """
    cut, refused, notes = {}, {}, []
    for patch_set in sets:
        if patch_set.side == FITTED and patch_set.name not in sides:
            raise PatchSetError(f"{patch_set.name}: fit the side first (fit_patch_side, or sides=)")
        present = [name for name in fractions.get(patch_set.name, ()) if name in plane.masks]
        if patch_set.sampling_mask is not None and patch_set.sampling_mask not in present:
            present.append(patch_set.sampling_mask)  # the cut refuses the set: mask_missing
        try:
            cut.update(cut_patch_set(patch_set, plane, fraction_masks=present, side=sides.get(patch_set.name)))
        except EmptyRegion as empty:
            cut.update(dict.fromkeys(patch_set.set_names, ()))
            notes.append(str(empty))
        except PlaneRefusal as refusal:
            refused.update(dict.fromkeys(patch_set.set_names, refusal.reason))
    return cut, refused, notes


def fit_patch_side(planes: Iterable[PatchPlane], patch_set: PatchSet) -> tuple[int, dict[str, str]]:
    """Fit the side of a ``cell`` set with ``side: fitted``: the largest interior object of its object set.

    Only planes the set will be cut on set the side: a plane without the set's mask
    (``mask_missing``) and one whose object mask the cut refuses (``label_out_of_range``,
    :func:`object_mask_refusal`) are left out and returned with their reason.

    Returns
    -------
    tuple
        The side in pixels, and plane text -> reason of each plane left out.

    Raises
    ------
    PatchSetError
        A set that is not a ``cell`` set with ``side: fitted``, or no plane with its mask.
    FitError
        ``FIT_NO_OBJECT`` when no plane holds an interior object.
    """
    if patch_set.mode != "cell" or patch_set.side != FITTED:
        raise PatchSetError(f"{patch_set.name}: only a cell set with side 'fitted' is fitted")
    name = patch_set.object_set
    planes = list(planes)
    having = [plane for plane in planes if name in plane.masks]
    if not having:
        raise PatchSetError(f"{patch_set.name}: no plane has the mask {name!r} to fit")
    fit = max_object_extent(((str(p), p.masks[name]) for p in having), name, refusal=object_mask_refusal)
    skipped = {str(plane): MASK_MISSING for plane in planes if name not in plane.masks}
    return fit.extent, {**skipped, **dict(fit.skipped or {})}


@dataclass(frozen=True)
class PlaneCut:
    """The patch sets cut on one plane of a run (:func:`cut_run_patch_sets`).

    Attributes
    ----------
    plane
        The plane's text, MorphoFeature's ``PlaneKey`` text exactly: the FOV key fields, then
        ``t<t>`` and ``z<z>`` for each axis the image has (:func:`~cellpatcher.object_extent.plane_text`).
    key, t, z
        Its FOV key and plane coordinates.
    cut
        Set name -> its descriptors.
    refused
        Set name -> its layer-0 reason, for a set not cut on this plane.
    notes
        The sets sampled in an empty region (cut with no patch).
    """

    plane: str
    key: tuple[str, str, str, str]
    t: int
    z: int
    cut: Mapping[str, tuple[PatchDescriptor, ...]]
    refused: Mapping[str, str]
    notes: tuple[str, ...]


def cut_run_patch_sets(
    inputs: RunInputs,
    sets: Sequence[PatchSet],
    *,
    fovs: Sequence[tuple[str, str, str, str]] | None = None,
    binary_mask_policy: str | None = None,
) -> Iterator[PlaneCut]:
    """Cut named patch sets on every plane of a run folder's FOVs, without MorphoFeature.

    The object sets of ``cell`` sets are asked of the run's resolver in the role ``objects``
    (``binary_mask_policy`` for a ``binary`` one) and read with ``RunInputs.read_objects``; the
    sampling masks of ``random`` sets in the role ``region``, read with ``RunInputs.read_mask``.
    A ``side: fitted`` set is fitted first over every plane (:func:`fit_patch_side`). Each plane's
    sampling masks also give their fractions.

    Raises
    ------
    PreprocessingCheckError
        The resolver's refusals, with their code and message unchanged, before any mask is read.
    ResolverVersionError
        ``RESOLVER_VERSION_UNSUPPORTED``, before any read.
    PatchSetError, FitError, ValueError
        As :func:`cut_sets` and :func:`fit_patch_side`; a FOV key the run does not have.
    """
    from cellpatcher.object_extent import _chosen

    sets = tuple(sets)
    selections = _chosen(_resolved(inputs, sets, binary_mask_policy), fovs)
    sides: dict[str, int] = {}
    for patch_set in sets:
        if patch_set.side == FITTED:
            sides[patch_set.name], _ = fit_patch_side(_run_planes(inputs, selections, sets), patch_set)
    fractions = {s.name: (s.sampling_mask,) if s.sampling_mask else () for s in sets}
    for plane in _run_planes(inputs, selections, sets):
        cut, refused, notes = cut_sets(sets, plane, fractions, sides)
        yield PlaneCut(str(plane), plane.key, plane.t or 0, plane.z or 0, cut, refused, tuple(notes))


def _resolved(inputs: RunInputs, sets: Sequence[PatchSet], policy: str | None) -> tuple:
    """Return the resolver's FOV selections for the sets' object sets and sampling masks."""
    from morphobricks_preprocessing import Capabilities, MaskRequest, Request

    from cellpatcher.run_request import _refusal_issue, check_resolver_version
    from cellpatcher.statistics import PreprocessingCheckError

    objects = dict.fromkeys(s.object_set for s in sets if s.mode == "cell")
    regions = dict.fromkeys(s.sampling_mask for s in sets if s.sampling_mask is not None)
    masks = (
        *(MaskRequest(name, "objects", policy) for name in objects),
        *(MaskRequest(name, "region") for name in regions),
    )
    capabilities = Capabilities(rgb_support=True, parent_labels_support=False)  # as every file run asks
    resolved = inputs.resolve_request(Request(masks=masks, capabilities=capabilities))
    check_resolver_version(resolved.provenance.resolver_version)
    if resolved.refused:
        raise PreprocessingCheckError([_refusal_issue(refusal, ()) for refusal in resolved.refusals])
    return resolved.selections


def _run_planes(inputs: RunInputs, selections: Sequence, sets: Sequence[PatchSet]) -> Iterator[PatchPlane]:
    """Yield the :class:`PatchPlane` of every plane of every selection, its masks read one plane at a time."""
    fov_of = {fov.relative_path: fov for fov in inputs.fovs()}
    for selection in selections:
        fov = fov_of[selection.relative_path]
        for t, z in ((plane.t, z) for plane in selection.planes for z in plane.z):
            masks = {}
            for mask in selection.masks:
                if mask.role == "objects":
                    masks[mask.mask_id] = inputs.read_objects(selection, mask.mask_id, t=t, z=z)
                else:
                    masks[mask.mask_id] = inputs.read_mask(fov, mask.source_type, z=z, t=t)
            plane_t, plane_z = run_plane(fov, t, z)  # MorphoFeature's PlaneKey (owner decision B1 Q10)
            yield PatchPlane(
                *selection.key,
                t=plane_t,
                z=plane_z,
                shape=inputs.plane_shape(fov),  # from the image's header: no pixel read
                masks=masks,
                text=plane_text(selection.key, plane_t, plane_z),
            )
