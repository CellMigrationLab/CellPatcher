# Decisions

> See also: [Docs map](../advanced/README.md) · [Normalization contract](../advanced/normalization_contract.md) · [Developer notes](developer_notes.md)

The owner's decisions that hold today, with their reasons. The exact rules they gave are in the
[normalization contract](../advanced/normalization_contract.md) and the
[configuration reference](../advanced/configuration_reference.md). Do not re-open a decision without the owner
([AGENTS.md §8](../../AGENTS.md#8-when-to-ask-before-acting)). The design brief and the milestones that led to them
are in this file's git history. `N...` numbers are the
[normalization brick's decisions](https://github.com/CellMigrationLab/morphobricks-normalization/blob/main/docs/developer/plan.md).

## 13. Decisions

The section keeps its old number because the code cites it.

### Normalization (D1–D16, October 2026, as revised since)

| ID | Decision | Why, or what revised it |
|---|---|---|
| D1 | Reuse the bricks' functions; reimplement nothing | Both bricks are core dependencies |
| D2 | Read every file through a preprocessing run | Replaces "preprocessing is optional" since v0.2.0 (design v0.4 §6) |
| D3 | Masks may be TIFF files or label images inside an OME-Zarr image | The preprocessing run pairs them |
| D4 | Parameters are per channel; time points are pooled unless `per_time_point` | RGB is the exception: one offset and scale for R, G and B (N33, N34) |
| D5 | Scopes `biological_repeat` (default), `fov`, `plane` and `patch`. Each group uses its own parameters | The condition and technical-repeat scopes were removed because they remove real differences (N29, N30, N32); the shared words are Spec ADR 0011's |
| D6 | Patch-scope pixels: the object (`mask`), its bounding box (`bbox`) or the whole patch (`patch`) | With `bbox`, a cell's parameters do not depend on the patch size |
| D7 | Group statistics are not masked | They describe whole planes, background included; a warning says so |
| D8 | A patch without intensity spread or finite pixels is discarded, and listed in one warning | Never kept unnormalized. A group without spread stops the run |
| D9 | Order: extract → normalize → mask → resize | Resized integers would be rounded; the mask fill is then in normalized units |
| D10 | float32, no clipping by default | Optional `normalization.clip`, applied by CellPatcher right after normalizing (D68) |
| D11 | No Z projection | Z>1 is refused on every route (issue #83); a projection is a recorded step of preprocessing |
| D12 | One normalization: the older per-image helpers are gone | Two could be applied one after the other |
| D13 | Three deliveries (normalized files, raw files plus parameters, in memory), with identical arrays | Normalized files are the default |
| D14 | Parameters are columns of `patches.csv`, one offset and scale pair per channel ID | N41, N42, Spec ADR 0003 HV2 |
| D15 | Filters see raw values | Their thresholds keep their meaning |
| D16 | An image that changed since the run stops the run | |

### Identity and masks

| ID | Decision |
|---|---|
| D02 | The FOV key is `condition` + `biological_repeat` + `technical_repeat` + `position_id` |
| D44 | `patch_id` comes from the FOV and the patch's own coordinates, never from run order |
| D45, D85 | `position_id` is always filled: the given one, else the image name without its extension, unique within its technical repeat |
| D47 | An in-memory integer mask is instance labels (below) |
| D86 | Identity rules (D-e), label checks (D-b), source checks and pairing come from the bricks; CellPatcher has no copy |
| D-h | Normalization is pinned where the pinned preprocessing pins it |

**[D47] An in-memory integer mask is instance labels, used as stored** (owner decision of 2026-10-26, kept on 17
November 2026, issue #124). Every non-zero value is one object, so a 0/1 or 0/255 mask is **one** object, however
many separate regions it has. *Why:* an array carries no representation, and its pixels cannot prove what it is
(Spec ADR 0005: a 0/1 `instances` mask is valid). Guessing from the values would label some masks silently, which
ADR 0005 BM2/BM4 forbid. The representation is declared where it exists: in a run folder, a mask declared `binary`
is refused as objects unless `binary_mask_policy` is set. A boolean or float array is refused in memory. The
rejected alternative was a `representation=` argument on every in-memory call. `tests/test_cell_strategy.py` pins
the behaviour.

### Routes, channels and releases

| Date | Decision |
|---|---|
| 2026-11-02 | `PatchTensorConfig.scale_policy` has no default and `channel_policy` defaults to `"keep"`: nothing is rescaled or repeated unless the code says so |
| 2026-11-02 | A release candidate gets no installer: pip and Colab only |
| 2026-11-02 | Template syncs are run by hand; the installers are tested by hand ([developer notes](developer_notes.md#installers)) |
| 2026-11-02 | The PyTorch notebook is a user notebook. The strategy examples need a preprocessing run |
| 2026-11-03 | Each image is read in its own layout: an axis is in its planes and `patch_id` only if the image has it |
| 2026-11-10 | Every run must have a published experiment description, on every route (Spec ADR 0002 AR10) |
| 2026-11-13 | Channels are chosen by canonical channel ID only, never by position; a label mask has one layer |
| 2026-12-05 | One file route, `run_folder`, and one settings file that holds every setting. Old config JSON files and every `run_config.json` stay readable by `load_settings` |

### Planned, not built

- The preprocessing steps inside the CellPatcher notebook (owner decision of 2026-11-02), only through
  preprocessing's declared embedding API, never by copying its code.
- Patching planes too large for memory, by reading only the windows of the patches.
- Reference parameters: one group's parameters applied to all patches.
