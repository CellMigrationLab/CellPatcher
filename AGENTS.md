# AGENTS.md — CellPatcher

> The rules for any AI agent or developer who changes this repository. Read it before you act. Prefer the
> repository's evidence over assumptions, and read the code, tests and pages concerned before a non-trivial change.

## 1. Project identity

CellPatcher turns microscopy images (and, for cell mode, segmentation masks) into reproducible patch datasets:
coordinates, optionally extracted and resized arrays, optionally exported files. Its modes are `cell`, `random`,
`grid` and `whole_fov`. It is one brick of MorphoBricks: it reads the run folder of
[morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing), normalizes with
[morphobricks-normalization](https://github.com/CellMigrationLab/morphobricks-normalization), and gives patches to
the feature-extraction and analysis repositories.

| | |
|---|---|
| Language | Python 3.11 to 3.14 |
| Install | `python -m pip install -e ".[test,zarr,notebook]"` (add `torch` for the adapter) |
| Check | `python tools/check.py` (pytest, Ruff, the MorphoBricks code rules and the ADR 0014 gates); `PYTHONPATH=src python -m pytest -q` for the tests alone |
| Dependencies | `setup.py`. The two bricks are core dependencies, pinned to full commits; normalization at the commit that preprocessing pins (owner decision D-h, `tests/test_dependency_pins.py`). `torch` is never a core dependency |

| Read | For |
|---|---|
| [docs/advanced/README.md](docs/advanced/README.md) | The map of every page |
| [Configuration reference](docs/advanced/configuration_reference.md) | Every setting, output file and column |
| [Normalization contract](docs/advanced/normalization_contract.md) | The exact normalization rules |
| [Decisions](docs/developer/plan.md) | The owner's decisions (D...) and why |
| [Developer notes](docs/developer/developer_notes.md) | How the code runs, the checks, notebooks, installers and the template |

## 2. Non-negotiable rules

These rules override other implementation preferences.

* **Changelog.** A PR adds `changelog.d/<branch-or-PR>.<added|changed|fixed|removed>.md`, never edits CHANGELOG.md; the release PR runs `tools/changelog.py assemble VERSION DATE` (`changelog.d/README.md`).
* **Keep the core package coordinate-first.** The pipeline is: (1) generate patch regions (`PatchRegion`
  coordinates and metadata) with a strategy, (2) optionally filter them on raw values, (3) optionally extract
  arrays, (4) optionally normalize them (D9), (5) optionally apply the label mask (cell mode only), (6) optionally
  resize, (7) optionally export. Strategies (`src/cellpatcher/strategies/`) only generate coordinates; the pipeline
  extracts and exports.
* **One route.** `run_folder` is the one file route; the command line and the notebook are wrappers of it, and
  `run_patching` runs the same pipeline on arrays (owner decision of 2026-12-05).
* **Keep Torch, DINO, GPU and model-specific logic out of the core package.** The optional
  `cellpatcher.torch_dataset` adapter is the one exception and must stay optional and model-agnostic.
* **Never rename or repurpose an existing `PatchRegion` field.** They are the columns of `patches.csv`
  (`src/cellpatcher/types.py`, `export.py`), and other repositories depend on them. New fields may be added, optional
  and `None` by default, after the existing ones.
* **The shared columns of §5** change, in meaning or in how they are filled, only with the owner's approval (§8).
* **Never hard-code machine-specific paths.** Use the config dataclasses, function arguments or environment
  variables.
* **Never break public interfaces** without the owner's explicit approval: `run_patching`, `run_folder`, the settings
  functions (`default_settings`, `load_settings`, `update_settings`, `save_settings`), the config dataclasses,
  `read_array`, `validate_image_and_mask_folders`, `scan_cell_patch_size`, `prepare_image_for_patching`,
  `iter_image_planes_for_patching`. Other repositories and the notebooks import them.
* **Keep public functionality usable from three contexts:** notebooks, the command line and scripts, and as an
  imported dependency.
* **Do not copy backend logic into notebooks.** They call the package.
* **Make the smallest coherent change needed for the task.** No unrelated refactors, dependency upgrades, renames or
  formatting changes.
* **Run relevant tests after code changes**; for substantive changes, the whole suite when the environment permits.
* **Never claim a test or validation command passed unless it was actually run successfully.** If something could
  not be run, say so.
* **Don't hand-edit generated or vendored files.** Generated: `requirements*.txt` (by
  `.tools/python/merge_requirements.py` from `notebooks/*/requirements.yaml`), `construct.yaml`, `environment.yaml`,
  `notebooks/README.md`, `docs/assets/*.png`. Vendored from MorphoBricks-Spec and pinned: `tools/gates/`,
  `tests/spec_fixtures/`, `src/cellpatcher/_brick_settings.py`, `tools/changelog.py`. Before changing a file of the
  LabConstrictor template (`app/`, `.tools/`, `.template_sync/`, most workflows), read the
  [developer notes](docs/developer/developer_notes.md#labconstrictor-template).

## 3. Coding standards

Follow PEP 8 and the Ruff configuration in `pyproject.toml`: 4-space indentation, and docstrings on public modules,
classes and functions. Follow the style of the code around.

* Descriptive names; no single-letter names outside obvious loop counters.
* Comments explain non-obvious reasoning, constraints or scientific assumptions; they do not narrate the code.
* Prefer simple, readable code. Functions are modular and focused; split one that is difficult to reason about.
* Reuse existing utilities before adding new ones. No abstractions for hypothetical future needs.
* Raise specific exceptions with descriptive messages: what went wrong and, where useful, what the caller should do.
  Never fail silently.

## 4. Repository structure

```text
src/cellpatcher/      the package; strategies/ holds one module per mode; defaults.toml declares every default
tests/                test_*.py, fixtures/ (small TIFFs), spec_fixtures/ (vendored)
docs/                 usage.md (entry guide), advanced/ (user pages), developer/, assets/ (generated figures)
notebooks/            three notebooks; notebooks/CellPatcher/CHANGELOG.md is the package's changelog
tools/                check.py, changelog.py, gates/ (vendored), gates_register.toml, the shrink-only baselines
app/, .tools/, .template_sync/   LabConstrictor packaging and CI tooling, not pipeline code
```

### File runs read through a preprocessing run

* `cellpatcher.run_open.open_run` opens the run with preprocessing's `RunInputs`, on every route. It refuses a run
  without a published experiment description (`A_DESCRIPTION_REQUIRED`; Spec ADR 0002 AR10, owner policy of
  2026-11-10). There is no undescribed path.
* CellPatcher discovers, pairs and reads no image or mask file itself. Images and masks come from
  `RunInputs.read_plane`, `read_mask` and `read_objects` (`cellpatcher.run_reading`), each image in its own layout:
  its T, Z and C roles, then Y, X. An axis is in an image's planes and `patch_id` only if that image has the role.
* A run is opened once per call and kept for that call only (`cellpatcher.run_session`).
* CellPatcher takes no volumes: `src/cellpatcher/morphobricks_consumer.toml` says `volume_support = "none"` (Spec ADR
  0009), and every route that opens a run checks the run against that file and refuses a Z-stack with
  `R_CONSUMER_DIMENSIONS_NOT_ALLOWED` before any read. There is no Z projection (issue #83): Z>1 is refused under
  every `z_policy`.
* `common.image_axes`/`mask_axes` other than `"YX"`, labels, and `normalization.experiment_root`/`masks_root` are for
  arrays in memory only; a file run refuses them. In memory, Y comes before X (`axes.refuse_transposed_inputs`).
* Tests build described runs only (`tests/helpers.py`: `preprocess`, `run_described`, `make_clean_run`, or
  preprocessing's `make_described_run` on the Spec fixtures). A test's description states each mask's
  representation: `instances` by default, `binary` through `representations={type: "binary"}` for a 0/1 region.

### Masks

* An `instances` mask is used as given (D47). **CellPatcher labels no mask.** A `binary` mask is an object set only
  in a file run, through the explicit `binary_mask_policy="connected_components"` (no default), which the run's
  resolver applies and records (`cellpatcher.run_request`; `mask_conversions` in `run_config.json`).
* The resolver's contract version must be in `run_request.SUPPORTED_RESOLVER_VERSIONS`
  (`RESOLVER_VERSION_UNSUPPORTED` otherwise), checked for every file run before any pixel is read. The resolver's
  refusals (`A_MASK_NOT_INSTANCES`, `A_MASK_UNCHECKED`, `A_SCOPE_INCOMPLETE`, `A_VOLUME_NOT_SUPPORTED`) are raised
  with their codes and messages unchanged.
* In memory an object set is a plain integer NumPy array, and `binary_mask_policy` is refused. Regions (fraction,
  sampling and windowed masks) are checked by normalization's `regions.check_region` (`MASK_REGION_INVALID`).
* `extraction.apply_mask` is for cell mode: it clears the pixels outside the patch's label before resizing.

### Settings

* `cellpatcher.settings` has the functions every brick shares (Spec ADR 0011), plus `config_from_settings` and
  `settings_from_config`. The defaults are declared once, in `defaults.toml`; `tests/test_settings.py` holds it equal
  to the config dataclasses, whose `slots=True` refuses an unknown attribute.
* One file holds every setting. `[common]` is only what every mode uses, each mode section only what that mode uses,
  and `[entry]` how cell mode picks its objects (Spec ADR 0013). The mode is `common.mode`.
* Facts of the run (`settings.NOT_SETTINGS`) and unknown names are refused.
* `run_config.json` is a run record, version 2, not a settings file. `load_settings` reads it, and old config JSON
  files, forever (owner decision of 2026-12-05).

### Identity

Patch identity lives in `src/cellpatcher/ids.py` (D44, D45). Never derive an identity from `image_id` or from list
order; every run refuses duplicate `patch_id` values.

## 5. Inter-repo interfaces

> The contract between this repository and the rest of MorphoBricks. Keep it accurate.

**Inputs.** A preprocessing run folder (`run_folder`), or arrays (`run_patching`). What a file run reads and refuses
is in the [configuration reference](docs/advanced/configuration_reference.md#how-a-run-reads-the-run-folder).

**Outputs.** `patches.csv`, `images.csv`, `positions.csv`, `run_config.json`, `settings_used.toml`,
`morphobricks_entry.json` and the patch files: the
[output folder](docs/advanced/configuration_reference.md#output-folder) defines every column. The rules:

* A `patches.csv` row and its `run_config.json` are enough to make the patch again.
* `images.csv` has one row per input image the run considered, also those that gave no patch. Every `patches.csv` row
  joins exactly one of its rows on `condition`, `biological_repeat`, `technical_repeat`, `image_id` and `image_file`.
* `positions.csv` has one row per position, with the IDs of the run's description. It never claims a status that
  CellPatcher did not observe: a failing image stops the run before any table is written.
* Array planes are matched to channels by `channel_ids`, never by position.
* Mask and patch columns are always present, empty when they do not apply.
* A TIFF patch has an explicit photometric, never guessed from its shape (issue #129).
* Readers of exported patches check the rows' `run_config.json` before they deliver any patch (issue #141):
  `read_patch_table`, `iter_exported_patches`, `ExportedPatchTorchDataset`.
* For other bricks: `read_patch_table`, `object_sides`, `object_boxes`, and the geometry checks
  `check_patch_bounds`, `check_patch_descriptors` and `context_bounds`
  ([Python examples](docs/advanced/api_examples.md#patch-geometry-for-other-programs)).

**Normalization.** Statistics, histograms, pooling, fitting (`fit`, `Parameters`) and settings come from the bricks
and are never reimplemented here; only `normalization.clip` is CellPatcher's own. The rules are in the
[normalization contract](docs/advanced/normalization_contract.md).

### Shared CSV column contract

Any CSV that connects this repository to another MorphoBricks repository **must** have these columns with exactly
these names. Do not silently change the meaning of one.

| Column | Type | Required | Notes |
| --- | --- | --- | --- |
| `condition` | string | Always | Experimental group |
| `biological_repeat` | string | Always | Biological replicate (format: `YYYY_MM_DD`, or `"single"`; the code does not check the format) |
| `technical_repeat` | string | Optional | A well, dish or coverslip within a biological repeat; never written into `biological_repeat`, because MorphoCoverage samples wells before fields. Constant for every row of one source image |
| `position_id` | string | If needed | One independently selected XY acquisition position. All its Z, C and T planes share it |
| `image_file` | string | Always | Source image file name; provenance, not the spatial sampling unit |
| `z` or `z0`/`z1` | int | If needed | 0-based Z plane (CellPatcher writes the half-open range `z0`/`z1`, one plane thick) |
| `c`, `t` | int | If needed | 0-based channel and time index |
| `mask_file` | string | If used | Mask file name |
| `patch_file` | string | If used | Patch file name |

**Folder levels:** `experiment/condition/biological_repeat/technical_repeat/images`. A level's meaning comes from its
position, not its name. Levels may be left out from the bottom up only; a missing level, or a label not given in
memory, is `"single"` (`SINGLE_CONDITION_LABEL`, `SINGLE_BIOLOGICAL_REPEAT_LABEL`, `SINGLE_TECHNICAL_REPEAT_LABEL`),
so the label columns are never empty. The preprocessing run applies the folder rules
([layout](docs/advanced/configuration_reference.md#folder-layout)); in memory, `image_metadata` gives the labels, and
they are never inferred from paths.

**The FOV key** is `condition` + `biological_repeat` + `technical_repeat` + `position_id` (D02). Z, C and T describe
observations within a position and never create a new FOV. `position_id` is always filled (D45, D85): the given one,
else the image name without its extension. An in-memory image with neither `position_id` nor `image_file` is refused.
Labels, `position_id` and plane indices follow the preprocessing brick's identity rules (D86, D-e) and labels its
`check_labels` (D-b). `patch_id` and the random seeds come from this key and the patch's coordinates:
[patch identity](docs/advanced/configuration_reference.md#patch-identity).

## 6. MorphoBricks pipeline

```text
raw_data/ + masks/  →  morphobricks-preprocessing  →  run folder
run folder          →  CellPatcher                 →  patches/
patches/            →  feature extraction          →  features.csv
features.csv        →  analysis and applications   →  results/
```

Check the current state of a downstream repository before you rely on its interface.

## 7. Glossary

| Term | Definition |
| --- | --- |
| Condition | An experimental group, e.g. `treated` or `control` |
| Biological repeat | One independent repetition of the experiment |
| Technical repeat | A well, dish or coverslip within a biological repeat |
| Position (FOV) | One XY acquisition position |
| Patch | A sub-region cropped from an image |
| Mask | An instance-label image: each non-zero integer is one object |
| Object set | The named set of objects a mask holds, e.g. `cells` |
| `PatchRegion` | The coordinates and metadata of one patch (`src/cellpatcher/types.py`) |

## 8. When to ask before acting

Ask the owner before:

* renaming or restructuring a public function or class, or changing the public API in `__init__.py`
* adding a required dependency
* changing an output format, a file structure, or a column of a table, the shared columns of §5 included
* changing a normalization rule or a recorded decision
* changing which notebook is the preferred one
* a change that needs updates in other MorphoBricks repositories
* a change that could alter scientific interpretation
* a destructive or difficult-to-reverse operation

Do not ask before writing or updating tests, adding docstrings, fixing clear bugs in private functions, improving
error messages, running checks, or making small internal changes that the task clearly needs.

For minor ambiguity, look first at the repository, its tests and similar code, and take the most conservative
reversible interpretation.

When a substantive task is done, report briefly what changed, which checks were actually run, and any important
assumption, limitation or open issue.
