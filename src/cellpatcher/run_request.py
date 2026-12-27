"""What a file run asks of its preprocessing run's resolver, and the cell-mode object set (layer: orchestration).

Spec ADR 0002 (the shared resolver) and ADR 0005 (one policy for binary masks, resolver
contract version 5): CellPatcher does not interpret the experiment description itself. A file
run builds one ``Request`` and reads through the ``FovSelection``s:

- the channel IDs ``extraction.split_channels`` names, which every image must have (``A_SCOPE_INCOMPLETE``
  otherwise; CP-3): each is then patched at its C index **in each image**, by the image's ``Fov.channel_ids``;
- in ``mode="cell"``, the object set by its **mask ID** (``matching.mask_id``):
  ``MaskRequest(mask_id, "objects", cell.binary_mask_policy)`` (CP-2). Its planes are read with
  preprocessing's ``RunInputs.read_objects``, the one helper that applies a recorded conversion
  (BM2, BM6): an ``instances`` mask as stored (D47: an ``instances`` mask holding 0 and 1 is one
  object); a ``binary`` mask, only with the explicit per-request policy, as its 8-connected
  components (BM1). CellPatcher labels nothing. Without the policy the resolver refuses a
  ``binary`` mask (``A_MASK_NOT_INSTANCES``); a policy on a Z-stack is ``A_VOLUME_NOT_SUPPORTED``.
  A ``parent_labels`` (grouped) mask is never an object set (``A_MASK_NOT_INSTANCES``), and a
  policy on a mask that is not ``binary`` is the resolver's own ``ValueError``, raised unchanged;
- in ``mode="random"``, the sampling mask by its mask ID as an **area**:
  ``MaskRequest(mask_id, "region")``. CellPatcher does not declare ``parent_labels_support``
  (it does not read groups), so a ``parent_labels`` mask comes back with the recorded marker
  ``conversion = "parent_labels_as_area"`` (every non-zero pixel inside, groups not kept), which
  is shown (:data:`PARENT_LABELS_AS_AREA_MESSAGE`). An ``instances`` or ``binary`` region is read
  as stored and taken as ``mask != 0`` by normalization's ``check_region`` (BM3, BM7).

The resolver is asked for every described file run, with an empty request when the run names no
channel, mask or region (grid, whole-FOV, mask-free random), and its version is checked right after
it answers, before anything else (:func:`check_resolver_version`, BM10): this CellPatcher supports exactly
:data:`SUPPORTED_RESOLVER_VERSIONS`. Its ``Provenance.mask_conversions`` records are copied as is
into ``run_config.json`` under ``mask_conversions`` (BM2). Every refusal of the resolver
(``A_SCOPE_INCOMPLETE``, ``A_MASK_UNCHECKED``, ``A_MASK_NOT_INSTANCES``, ``A_VOLUME_NOT_SUPPORTED``, ...)
is raised with its code and its message unchanged before any pixel is read; no subset is taken.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from morphobricks_preprocessing.run_inputs import RunInputs
    from morphobricks_preprocessing.run_inputs_request import (
        Capabilities,
        FovSelection,
        MaskSelection,
        Request,
        ResolvedRequest,
    )

    from cellpatcher.config import CellPatcherConfig

PREPROCESSING_COMMAND = (
    "morphobricks-preprocessing describe <experiment> (it prints the command that publishes the description), "
    "then morphobricks-preprocessing declare-masks --output <output folder> --masks <masks folder> "
    "--type <mask type>=instances, then morphobricks-preprocessing check <experiment> --masks <masks folder>, "
    "then morphobricks-preprocessing run <experiment> --masks <masks folder>, then "
    "morphobricks-preprocessing masks --output <output folder> (without masks, leave out declare-masks, "
    "--masks and masks), or the preprocessing notebook"
)

MASK_TYPE_SETTING = "common.matching.mask_type"
"""The settings key (``cellpatcher.settings``) a file run's refusals name for ``config.matching.mask_type``."""
MASK_ID_SETTING = "entry.mask_id"
"""The settings key a file run's refusals name for ``config.matching.mask_id`` (cell mode only, in ``[entry]``)."""

SUPPORTED_RESOLVER_VERSIONS = frozenset({5})
"""The resolver contract versions this CellPatcher reads (Spec ADR 0005 BM10): exactly 5, never ">= 5"."""

CONNECTED_COMPONENTS_MESSAGE = (
    "{mask_id!r}: the binary mask is converted to objects by connected_components (8-connected), as the "
    "preprocessing run's resolver recorded (run_config.json, mask_conversions); its label_id values are "
    "computed by RunInputs.read_objects, not taken from the mask."
)
"""How a ``binary`` object set read with the recorded conversion is shown, with its mask ID."""

RANDOM_WHOLE_IMAGE_MESSAGE = (
    "This run has masks; random patches are drawn from the whole image. "
    f"Set {MASK_TYPE_SETTING} to sample inside one."
)
"""Shown (once, as a ``UserWarning``) when a random run with masks available names none (issue #162)."""


@dataclass(frozen=True)
class ObjectMask:
    """The cell-mode object set as the resolver selected it.

    Attributes
    ----------
    mask_id
        The description's mask ID.
    source_type
        The mask type the run recorded its files under.
    representation
        ``instances`` (read as stored) or ``binary`` (read with *conversion*).
    conversion
        The recorded ``binary_mask_policy`` (``connected_components``), or None.
    selections
        Each image's ``FovSelection``, keyed by its relative path: what
        ``RunInputs.read_objects(selection, mask_id, t, z)`` reads.
    """

    mask_id: str
    source_type: str
    representation: str
    conversion: str | None = None
    selections: Mapping[str, FovSelection] = field(default_factory=dict, compare=False, repr=False)


PARENT_LABELS_AS_AREA = "parent_labels_as_area"
"""The resolver's marker for a ``parent_labels`` region read as an area (preprocessing ``PARENT_LABELS_AS_AREA``)."""

PARENT_LABELS_AS_AREA_MESSAGE = "{mask_id!r}: parent_labels used as an area; grouping not kept"
"""How a ``parent_labels`` region read as an area is shown (experiment-v1 §4.5b), with its mask ID."""


@dataclass(frozen=True)
class RegionMask:
    """The random-mode sampling mask as the resolver selected it, as an area.

    Attributes
    ----------
    mask_id
        The description's mask ID.
    representation
        Its declared representation (``instances``, ``binary`` or ``parent_labels``).
    conversion
        The resolver's recorded marker: ``"parent_labels_as_area"`` for a ``parent_labels`` mask
        (CellPatcher does not declare ``parent_labels_support``), else None.
    """

    mask_id: str
    representation: str
    conversion: str | None = None


@dataclass(frozen=True)
class ResolvedRun:
    """What the resolver selected for a file run.

    Attributes
    ----------
    object_mask
        The cell-mode object set (CP-2); None outside cell mode.
    region_mask
        The random-mode sampling mask (W3); None when no region was asked.
    issues
        Every refusal of the resolver as a preprocessing issue with its code and message (nothing is
        selected then); the caller raises them (``PreprocessingCheckError``) before any read.
    mask_conversions
        The resolver's ``Provenance.mask_conversions`` as records (``mask_id``, ``conversion``,
        ``connectivity``, ``labeller``), in its order: what ``run_config.json`` copies (BM2).
    """

    object_mask: ObjectMask | None = None
    issues: tuple = ()
    region_mask: RegionMask | None = None
    mask_conversions: tuple[dict, ...] = ()


def resolve_run(
    inputs: RunInputs,
    ids: tuple[str, ...],
    mask_id: str | None,
    policy: str | None,
    *,
    region_id: str | None = None,
) -> ResolvedRun:
    """Resolve the run's channel IDs, (with *mask_id*, cell mode) its object set and (with *region_id*) its area.

    *ids* are the channel IDs ``extraction.split_channels`` names (may be empty); *policy* is
    ``cell.binary_mask_policy``, the request field passed to the resolver as is; *region_id* is
    the random-mode sampling mask's ID, asked in the role ``region``. CellPatcher declares RGB
    support (P24) and not ``parent_labels_support``. The resolver is asked for every described
    file run, also when there are no IDs, no mask and no region (grid, whole-FOV and mask-free
    random runs): the request is then empty, which the resolver's contract allows (``Request()``'s
    fields all default to nothing), and selects nothing. Preprocessing v0.6.0 gives a resolver's
    contract version only in ``ResolvedRequest.provenance.resolver_version``, so asking is the one
    way to read it (CellPatcher v0.7.1, CP1; v0.7.0 skipped the check then).

    The resolver's version is checked first (:func:`check_resolver_version`), before any pixel read,
    output or record. Every refusal of
    the resolver comes back in :attr:`ResolvedRun.issues`, each with its code and message:
    ``A_SCOPE_INCOMPLETE`` for a channel or mask some image lacks (an undeclared ID is present in
    0 of n), ``A_MASK_UNCHECKED`` for a mask file the mask step has not checked,
    ``A_MASK_NOT_INSTANCES`` for a ``binary`` mask without ``cell.binary_mask_policy`` or a
    ``parent_labels`` mask as objects, ``A_VOLUME_NOT_SUPPORTED`` for a conversion on a Z-stack.
    Nothing is selected then.

    Raises
    ------
    morphobricks_normalization.contracts.ResolverVersionError
        ``RESOLVER_VERSION_UNSUPPORTED``, before any read, for a resolver whose contract version
        is not in :data:`SUPPORTED_RESOLVER_VERSIONS`.
    ValueError
        The resolver's own, unchanged, for a malformed request (``cell.binary_mask_policy`` on a
        mask that is not declared ``binary``).
    """
    # Spec ADR 0005 BM10: every described file run is checked, also one that asks for nothing (CP1).
    resolved = ask(inputs, build_request(ids, mask_id, policy, region_id))
    conversions = tuple(conversion.as_record() for conversion in resolved.provenance.mask_conversions)
    if resolved.refused:
        issues = tuple(_refusal_issue(refusal, ids, region_id) for refusal in resolved.refusals)
        return ResolvedRun(issues=issues, mask_conversions=conversions)
    object_mask = None
    if mask_id is not None:
        object_mask = _object_mask(resolved.selections, mask_id)
    region_mask = None
    if region_id is not None:
        region_mask = _region_mask([_selected(s, region_id, "region") for s in resolved.selections])
    return ResolvedRun(object_mask, region_mask=region_mask, mask_conversions=conversions)


def ask(inputs: RunInputs, request: Request) -> ResolvedRequest:
    """Ask the run's resolver *request* and check its contract version before anything else (BM10).

    The one place CellPatcher asks the resolver: :func:`resolve_run`, the entry's record and the
    crop-extent fit all call it. Refusals are left in the answer (:func:`raise_refusals`).

    Raises
    ------
    morphobricks_normalization.contracts.ResolverVersionError
        ``RESOLVER_VERSION_UNSUPPORTED``.
    """
    resolved = inputs.resolve_request(request)
    check_resolver_version(resolved.provenance.resolver_version)
    return resolved


def raise_refusals(resolved: ResolvedRequest, ids: tuple[str, ...] = (), region_id: str | None = None) -> None:
    """Raise the resolver's refusals as one ``PreprocessingCheckError``, codes and messages unchanged."""
    if resolved.refused:
        from cellpatcher.statistics import PreprocessingCheckError

        raise PreprocessingCheckError([_refusal_issue(refusal, ids, region_id) for refusal in resolved.refusals])


def check_resolver_version(found: int) -> None:
    """Refuse a resolver whose contract version this CellPatcher does not support (Spec ADR 0005 BM10).

    Called immediately after ``resolve_request`` returns, before any pixel read, output or record.

    Raises
    ------
    morphobricks_normalization.contracts.ResolverVersionError
        ``RESOLVER_VERSION_UNSUPPORTED`` from normalization's one constructor, unchanged, when
        *found* is not in :data:`SUPPORTED_RESOLVER_VERSIONS`.
    """
    if found not in SUPPORTED_RESOLVER_VERSIONS:
        from morphobricks_normalization.contracts import refuse_resolver_version

        raise refuse_resolver_version(found, SUPPORTED_RESOLVER_VERSIONS)


def _selected(selection: FovSelection, mask_id: str, role: str) -> MaskSelection:
    """Return the ``(mask_id, role)`` mask selection of one image."""
    for mask in selection.masks:
        if (mask.mask_id, mask.role) == (mask_id, role):
            return mask
    raise ValueError(f"The resolver selected no {role!r} use of the mask {mask_id!r} for {selection.relative_path}.")


def build_request(ids: tuple[str, ...], mask_id: str | None, policy: str | None, region_id: str | None) -> Request:
    """Return the run's ``Request``: the channel IDs, in cell mode the object set with its policy, the region."""
    from morphobricks_preprocessing import MaskRequest, Request

    masks = () if mask_id is None else (MaskRequest(mask_id, "objects", policy),)
    if region_id is not None:
        masks = (*masks, MaskRequest(region_id, "region"))
    return Request(channel_ids=tuple(ids), masks=masks, capabilities=capabilities())


def capabilities() -> Capabilities:
    """Return what CellPatcher declares to the resolver: RGB support (P24), not ``parent_labels_support``."""
    from morphobricks_preprocessing import Capabilities

    return Capabilities(rgb_support=True, parent_labels_support=False)


def _refusal_issue(refusal: object, ids: tuple[str, ...], region_id: str | None = None) -> object:
    """Return one resolver refusal as a preprocessing issue: its code and message unchanged, the setting in the action.

    Spec ADR 0005 (construction and propagation): the resolver's message is passed on as is;
    what CellPatcher adds (the setting behind it and what to do) is the issue's suggested action.
    """
    from morphobricks_preprocessing.validation import error

    if refusal.subject in ids:
        setting = f"extraction.split_channels names {refusal.subject!r}"
        hint = (
            "Name channel IDs every image of the run has (the run's description lists them), or select and "
            "record an eligible subset in preprocessing."
        )
    else:
        setting = (
            f"The random-mode sampling mask ({MASK_TYPE_SETTING}) {refusal.subject!r}" if refusal.subject == region_id
            else f"The cell-mode object set ({MASK_ID_SETTING}; config matching.mask_id) {refusal.subject!r}"
        )
        hint = _MASK_HINTS.get(refusal.code, "See the message; the run's description declares its masks.")
        if refusal.code == "A_MASK_NOT_INSTANCES" and "parent_labels" in refusal.message:
            hint = _PARENT_LABELS_HINT
    return error(refusal.code, refusal.message, list(refusal.files), f"{setting}. {hint}")


_MASK_HINTS = {
    "A_MASK_NOT_INSTANCES": (
        "A binary mask has no object identity. Set entry.binary_mask_policy = \"connected_components\" "
        "(config: cell.binary_mask_policy) to have the "
        "preprocessing run convert it to its 8-connected components for this run (recorded in run_config.json "
        "under mask_conversions), or use an instances mask."
    ),
    "A_VOLUME_NOT_SUPPORTED": (
        "A binary mask is converted plane by plane in 2-D only. Project the stack in morphobricks-preprocessing, "
        "or convert it to an instances mask there."
    ),
    "A_MASK_UNCHECKED": (
        "Run preprocessing's masks step on the run's output folder, then patch again. If the masks folder was moved "
        "without the experiment, first run preprocessing again with --masks naming the new folder."
    ),
    "A_SCOPE_INCOMPLETE": "Name a mask ID of the run's description that every image has, or complete the masks.",
}

_PARENT_LABELS_HINT = (
    "A parent_labels (grouped) mask is never an object set and is never converted (no binary_mask_policy applies). "
    f"Name an instances mask of the run's description as the cell-mode objects ({MASK_ID_SETTING}; "
    "config matching.mask_id)."
)


def _region_mask(selections: list[MaskSelection]) -> RegionMask:
    """Return the area the resolver selected (the same declared mask for every image), showing a recorded marker."""
    first = selections[0]
    if any((s.mask_id, s.representation, s.conversion) != (first.mask_id, first.representation, first.conversion)
           for s in selections):
        raise ValueError(f"The resolver selected the mask {first.mask_id!r} differently for different images.")
    if first.conversion not in (None, PARENT_LABELS_AS_AREA):
        raise ValueError(f"The resolver selected the area {first.mask_id!r} with conversion {first.conversion!r}, "
                         "which this CellPatcher does not apply.")
    if first.conversion is not None:
        warnings.warn(PARENT_LABELS_AS_AREA_MESSAGE.format(mask_id=first.mask_id), UserWarning, stacklevel=4)
    return RegionMask(first.mask_id, first.representation, first.conversion)


def _object_mask(selections: tuple[FovSelection, ...], mask_id: str) -> ObjectMask:
    """Return the object set the resolver selected (the same declared mask for every image), showing a conversion."""
    chosen = [_selected(s, mask_id, "objects") for s in selections]
    first = chosen[0]
    if any((s.mask_id, s.source_type, s.representation, s.conversion) != (
        first.mask_id, first.source_type, first.representation, first.conversion
    ) for s in chosen):
        raise ValueError(f"The resolver selected the mask {first.mask_id!r} differently for different images.")
    if first.conversion is not None:
        warnings.warn(CONNECTED_COMPONENTS_MESSAGE.format(mask_id=first.mask_id), UserWarning, stacklevel=4)
    by_path = {selection.relative_path: selection for selection in selections}
    return ObjectMask(first.mask_id, first.source_type, first.representation, first.conversion, by_path)


@dataclass(frozen=True)
class RunRequest:
    """What a file run asks the resolver (:func:`request_for`).

    Attributes
    ----------
    ids
        The channel IDs ``extraction.split_channels`` names (empty: every channel).
    mask_type
        The mask type read by type (None when no mask is read, or cell mode names ``matching.mask_id``).
    mask_id
        The cell mode's object set (None outside cell mode or without masks).
    region_id
        The random mode's sampling mask, asked as an area (None when there is none).
    """

    ids: tuple[str, ...]
    mask_type: str | None
    mask_id: str | None
    region_id: str | None


def masks_used(config: CellPatcherConfig) -> bool:
    """Return whether the run reads masks: always in ``cell`` mode, in ``random`` mode when a setting asks.

    ``random`` mode samples inside a mask when ``matching.mask_type`` is set or ``random.min_mask_fraction``
    is above 0 (which needs a mask, in memory too; 0 excludes nothing). ``grid`` and ``whole_fov`` read
    none. Only the settings decide (issue #162): a masks folder, recorded by the run or given, only says
    where the run's masks are now (owner decision of 2026-11-02), and the run checks its masks there.
    """
    if config.mode == "random":
        return config.matching.mask_type is not None or bool(config.random.min_mask_fraction)
    return config.mode == "cell"


def request_for(config: CellPatcherConfig, inputs: RunInputs, use_masks: bool) -> RunRequest:
    """Return what *config* asks the run's resolver: its channel IDs, object set and sampling mask.

    The one place a file run's request is chosen: :func:`cellpatcher.file_runs.open_file_run` and the entry's record
    (:mod:`cellpatcher.entry`) both call it. *use_masks* is :func:`masks_used`, or False for a step
    that reads no mask (the notebook's parameters per group). A random run with masks available whose settings ask
    for none is told that it samples the whole image (a ``UserWarning``, like the conversion notices).

    Raises
    ------
    ValueError
        For a mask type or mask ID the run cannot give unambiguously.
    """
    by_id = config.mode == "cell" and config.matching.mask_id is not None  # the mask type is the selection's
    reads_type = use_masks and not by_id
    by_mask_id = f"{MASK_ID_SETTING} to the description's mask ID of the object set" if config.mode == "cell" else None
    mask_type = run_mask_type(
        config.matching.mask_type, inputs, f"mode={config.mode!r}", setting=MASK_TYPE_SETTING, alternative=by_mask_id,
    ) if reads_type else None
    if config.mode == "random" and not masks_used(config) and inputs.mask_types():
        warnings.warn(RANDOM_WHOLE_IMAGE_MESSAGE, UserWarning, stacklevel=1)
    split = config.extraction.split_channels
    ids = () if isinstance(split, bool) else tuple(split)  # channel IDs; each image's are its own (Fov.channel_ids)
    mask_id = _cell_mask_id(config, inputs, mask_type) if use_masks else None
    region_id = _region_mask_id(config, inputs, mask_type) if use_masks else None
    return RunRequest(ids, mask_type, mask_id, region_id)


def _cell_mask_id(config: CellPatcherConfig, inputs: RunInputs, mask_type: str | None) -> str | None:
    """Return the mask ID cell mode asks the resolver for: ``matching.mask_id``, or the declared mask of *mask_type*.

    ``matching.mask_type`` given with ``matching.mask_id`` must be that mask's source type. None outside cell mode.
    """
    if config.mode != "cell":
        return None
    declared = inputs.description().masks
    wanted = config.matching.mask_id
    if wanted is not None:
        given = config.matching.mask_type
        if given is not None and wanted in declared and declared[wanted].source_type != given:
            raise ValueError(
                f"{MASK_ID_SETTING}={wanted!r} is the mask of source type {declared[wanted].source_type!r}, but "
                f"{MASK_TYPE_SETTING}={given!r}: name one mask (leave {MASK_TYPE_SETTING} unset)."
            )
        return wanted
    ids = sorted(mask_id for mask_id, mask in declared.items() if mask.source_type == mask_type)
    if len(ids) != 1:
        raise ValueError(
            f"The run's description declares {len(ids)} masks of source type {mask_type!r} "
            f"({', '.join(ids) or 'none'}): set {MASK_ID_SETTING} (config matching.mask_id) to the "
            "description's mask ID of the object set."
        )
    return ids[0]


def _region_mask_id(config: CellPatcherConfig, inputs: RunInputs, mask_type: str | None) -> str | None:
    """Return the mask ID random mode asks the resolver for as an area: the description's mask of *mask_type*.

    None outside random mode, and when the description declares no mask of that source type (the run's mask
    is then read as before, non-zero inside; only a declared mask can be ``parent_labels``).
    """
    if config.mode != "random" or mask_type is None:
        return None
    ids = sorted(mask_id for mask_id, mask in inputs.description().masks.items() if mask.source_type == mask_type)
    return ids[0] if len(ids) == 1 else None


def run_mask_type(
    wanted: str | None, inputs: RunInputs, reader: str, *, setting: str = "mask_type", alternative: str | None = None,
) -> str:
    """Return the mask type *reader* reads: *wanted* (``matching.mask_type``), or the run's only type.

    *setting* is the name the caller's user sets *wanted* by (a file run's settings key
    ``common.matching.mask_type``, or ``validate_image_and_mask_folders``' ``mask_type``); *alternative*,
    another setting that also resolves several types (cell mode's ``entry.mask_id``), is named first.
    """
    types = inputs.mask_types()
    if not types:
        raise ValueError(
            f"{reader} reads masks, but the preprocessing run in {inputs.output_folder} recorded none. "
            f"Run preprocessing with the masks folder ({PREPROCESSING_COMMAND})."
        )
    if wanted is None and len(types) > 1:
        choice = f"{setting} to the one to use"
        if alternative:
            choice = f"{alternative}, or {choice}"
        raise ValueError(
            f"The preprocessing run recorded {len(types)} mask types ({', '.join(types)}); set {choice}."
        )
    if wanted is not None and wanted not in types:
        raise ValueError(
            f"{setting}={wanted!r} is not a mask type of the preprocessing run, which recorded "
            f"{', '.join(map(repr, types))}."
        )
    return wanted if wanted is not None else types[0]
