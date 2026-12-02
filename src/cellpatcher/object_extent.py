"""The run-level crop extent: one object set's largest interior object (Spec ADR 0012 FP3).

The extent is the **true maximum** bounding-box side, in pixels, over every object of an object
set in every plane fitted, leaving out the objects that touch the image border (preprocessing's
``border_labels``, the one border rule, FP9). A brick that crops objects at this one size and
resizes every crop by the same factor keeps the differences in cell size. The record names the
largest object (plane and label), so an outlier such as a merged object is visible, and counts
the objects and planes the fit saw.

Moved from MorphoFeature's ``object_extent.fit_max_object_extent`` (MorphoFeature decision D48),
unchanged: the same values and the same record keys (ADR 0012 T4). The geometry is CellPatcher's
own :func:`~cellpatcher.object_geometry.object_sides`, the boxes its cell scan cuts, so a fitted
extent and CellPatcher's patches agree. :func:`max_object_extent` takes planes read by the caller
(MorphoFeature, FOVs held in memory); :func:`fit_max_object_extent` reads a run folder through
``RunInputs.read_objects`` (MorphoEmbed run alone, ADR 0012 FP6).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

from cellpatcher.object_geometry import object_sides

if TYPE_CHECKING:
    from morphobricks_preprocessing.run_inputs import RunInputs

FovKey = tuple[str, str, str, str]


@dataclass(frozen=True)
class CropExtent:
    """One object set's fitted crop extent.

    Attributes
    ----------
    object_set
        The object set (mask ID) fitted.
    extent
        The largest interior bounding-box side, in pixels.
    plane
        The plane text of the largest object.
    label_id
        Its label.
    n_objects
        The interior objects seen, over every plane fitted.
    n_planes
        The planes fitted (planes left out by ``refusal`` not counted).
    skipped
        Plane text -> reason of each plane left out, when a ``refusal`` was given; else None.
    """

    object_set: str
    extent: int
    plane: str
    label_id: int
    n_objects: int
    n_planes: int
    skipped: Mapping[str, str] | None = field(default=None)

    def __post_init__(self) -> None:
        if self.skipped is not None:
            object.__setattr__(self, "skipped", MappingProxyType(dict(self.skipped)))

    def record(self) -> dict[str, object]:
        """Return the fit's record: ``extent``, ``plane``, ``label_id``, ``n_objects``, ``n_planes``[, ``skipped``].

        MorphoFeature's record keys and order, unchanged (its ``object_extent.py``); ``skipped`` only
        when a ``refusal`` was given.
        """
        found: dict[str, object] = {
            "extent": self.extent,
            "plane": self.plane,
            "label_id": self.label_id,
            "n_objects": self.n_objects,
            "n_planes": self.n_planes,
        }
        if self.skipped is not None:
            found["skipped"] = dict(self.skipped)
        return found


def max_object_extent(
    planes: Iterable[tuple[str, ArrayLike]],
    object_set: str,
    *,
    refusal: Callable[[ArrayLike], str | None] | None = None,
    keep_border_objects: bool = False,
    min_area: int | None = None,
    max_area: int | None = None,
) -> CropExtent:
    """Return an object set's largest interior bounding-box side over the planes given.

    Parameters
    ----------
    planes
        ``(plane text, object mask)`` of every plane, read one at a time by the caller.
    object_set
        The object set's name, in messages and the result.
    refusal
        Optional check of one plane's object mask by the brick that will cut it: the layer-0
        reason the plane will be refused for, or None. A refused plane's objects are never cut,
        so they do not set the extent; the plane is left out and recorded in ``skipped``.
    keep_border_objects
        True: the objects touching the image border count too (a cell run that keeps them,
        ``cell.keep_border_objects``). Default False: FP3's interior objects only.
    min_area, max_area
        Only the objects of at least ``min_area`` and at most ``max_area`` pixels count (a cell
        run's area bounds); None: no bound. The defaults keep FP3's fit unchanged.

    Returns
    -------
    CropExtent

    Raises
    ------
    ValueError
        No plane given, or a mask that is not a 2-D mask of whole-number labels from 0 to the int32
        maximum (preprocessing's ``checked_labels``, message naming the plane).
    FitError
        ``FIT_NO_OBJECT`` (preprocessing's constructor) when no plane holds an interior object.
    """
    from morphobricks_preprocessing.fit_errors import fit_no_object

    best: tuple[int, str, int] | None = None
    count = n_planes = 0
    skipped: dict[str, str] = {}
    for plane, mask in planes:
        n_planes += 1
        reason = refusal(mask) if refusal is not None else None
        if reason is not None:
            skipped[str(plane)] = reason
            continue
        sides = _kept_sides(mask, f"mask {object_set!r} of {plane}", keep_border_objects, min_area, max_area)
        count += len(sides)
        for label, side in sides.items():
            if best is None or side > best[0]:
                best = (side, str(plane), label)
    if n_planes == 0:
        raise ValueError(f"no plane given to fit the crop extent of {object_set!r}")
    if best is None:
        raise fit_no_object(object_set)
    return CropExtent(
        object_set,
        extent=best[0],
        plane=best[1],
        label_id=best[2],
        n_objects=count,
        n_planes=n_planes - len(skipped),
        skipped=skipped if refusal is not None else None,
    )


def _kept_sides(
    mask: ArrayLike, name: str, keep_border: bool, min_area: int | None, max_area: int | None
) -> dict[int, int]:
    """Return label -> bounding-box side of the objects a fit counts (FP3's interior ones by default)."""
    if not keep_border and min_area is None and max_area is None:
        return object_sides(mask, name)
    from morphobricks_preprocessing import border_labels

    from cellpatcher.object_geometry import object_boxes

    boxes = object_boxes(mask, name)
    border = frozenset() if keep_border else border_labels(mask, name)
    return {
        int(label): int(side)
        for label, side, area in zip(boxes.labels, boxes.side, boxes.area, strict=True)
        if int(label) not in border
        and (min_area is None or area >= min_area)
        and (max_area is None or area <= max_area)
    }


def plane_text(key: Sequence[str], t: int | None, z: int | None) -> str:
    """Return a plane's text: MorphoFeature's ``PlaneKey`` text (``str(PlaneKey)``), exactly.

    The four FOV key fields, then ``t<t>`` when ``t`` is not None and ``z<z>`` when ``z`` is not
    None, joined by ``/``: ``CTRL/rep1/tech1/pos1``, ``CTRL/rep1/tech1/pos1/t0/z3`` (owner decision
    B1 Q10 of 2 December 2026). A run's plane has ``t`` and ``z`` for each axis its image has
    (:func:`run_plane`), even of one plane.
    """
    axes = [f"t{t}"] if t is not None else []
    axes += [f"z{z}"] if z is not None else []
    return "/".join([*key, *axes])


def run_plane(fov: object, t: int, z: int) -> tuple[int | None, int | None]:
    """Return a run plane's ``(t, z)`` as MorphoFeature's ``PlaneKey`` has them: None for an axis the image lacks.

    ``fov`` is preprocessing's ``Fov`` (its ``roles``): ``t`` when the image has a ``T`` axis,
    ``z`` when it has a ``Z`` axis, whatever their length.
    """
    roles = set(fov.roles)
    return (t if "T" in roles else None), (z if "Z" in roles else None)


def fit_max_object_extent(
    inputs: RunInputs,
    object_sets: Sequence[str],
    *,
    fovs: Sequence[FovKey] | None = None,
    binary_mask_policy: str | None = None,
    keep_border_objects: bool = False,
    min_area: int | None = None,
    max_area: int | None = None,
) -> dict[str, CropExtent]:
    """Fit :func:`max_object_extent` of each object set over a run folder's FOVs.

    Each object set is asked of the run's resolver in the role ``objects`` (with
    ``binary_mask_policy`` for a ``binary`` mask, Spec ADR 0005) and every plane of every FOV is
    read with ``RunInputs.read_objects``, one plane at a time.

    Parameters
    ----------
    inputs
        A validated run (``RunInputs.open``).
    object_sets
        The mask IDs to fit, each once.
    fovs
        The FOV keys to fit (the request's FOV scope); None: every FOV of the run.
    binary_mask_policy
        ``"connected_components"`` to use a ``binary`` mask's components as its objects.
    keep_border_objects, min_area, max_area
        Which objects count, as :func:`max_object_extent` takes them; the defaults are FP3's fit.

    Returns
    -------
    dict
        ``{object_set: CropExtent}``, in the order asked.

    Raises
    ------
    PreprocessingCheckError
        The resolver's refusals (``A_MASK_NOT_INSTANCES``, ``A_SCOPE_INCOMPLETE``, ...), each with its
        code and message unchanged, before any mask is read.
    ResolverVersionError
        ``RESOLVER_VERSION_UNSUPPORTED``, before any read.
    FitError
        ``FIT_NO_OBJECT``.
    ValueError
        No object set, one named twice, a FOV key the run does not have, or a mask
        :func:`max_object_extent` refuses.
    """
    from morphobricks_preprocessing import Capabilities, MaskRequest, Request

    from cellpatcher.run_request import _refusal_issue, check_resolver_version
    from cellpatcher.statistics import PreprocessingCheckError

    names = tuple(object_sets)
    if not names or len(set(names)) != len(names):
        raise ValueError("give the object sets to fit, each once")
    masks = tuple(MaskRequest(name, "objects", binary_mask_policy) for name in names)
    capabilities = Capabilities(rgb_support=True, parent_labels_support=False)  # as every file run asks
    resolved = inputs.resolve_request(Request(masks=masks, capabilities=capabilities))
    check_resolver_version(resolved.provenance.resolver_version)
    if resolved.refused:
        raise PreprocessingCheckError([_refusal_issue(refusal, ()) for refusal in resolved.refusals])
    selections = _chosen(resolved.selections, fovs)
    kept = {"keep_border_objects": keep_border_objects, "min_area": min_area, "max_area": max_area}
    return {name: max_object_extent(_run_planes(inputs, selections, name), name, **kept) for name in names}


def _chosen(selections: Sequence, fovs: Sequence[FovKey] | None) -> list:
    """Return the selections of the FOV keys asked (all when None), in the run's order."""
    if fovs is None:
        return list(selections)
    wanted = {tuple(key) for key in fovs}
    if not wanted or len(wanted) != len(fovs):
        raise ValueError("the FOVs to fit are empty or name a FOV twice")
    unknown = wanted - {selection.key for selection in selections}
    if unknown:
        raise ValueError(f"{'/'.join(sorted(unknown)[0])} is not a FOV of this run")
    return [selection for selection in selections if selection.key in wanted]


def _run_planes(inputs: RunInputs, selections: Sequence, object_set: str) -> Iterable[tuple[str, ArrayLike]]:
    """Yield ``(plane text, object labels)`` of every plane of every selection, read one at a time."""
    fov_of = {fov.relative_path: fov for fov in inputs.fovs()}
    for selection in selections:
        fov = fov_of[selection.relative_path]
        for t, z in ((plane.t, z) for plane in selection.planes for z in plane.z):
            text = plane_text(selection.key, *run_plane(fov, t, z))
            yield text, inputs.read_objects(selection, object_set, t=t, z=z)
