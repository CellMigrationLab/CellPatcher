# AGENTS.md — CellPatcher

> This file is the authoritative context for any AI agent working in this
> repository. Read it before taking action. Prefer repository evidence over
> assumptions, and inspect the relevant code, tests, and documentation before
> making non-trivial changes.

---

## 1. Project identity

| Field       | Value                                                                                                                                                    |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Repo        | `CellMigrationLab/CellPatcher`                                                                                                                            |
| Purpose     | Turns microscopy images (and, for cell mode, segmentation masks) into reproducible patch datasets — coordinates, optionally extracted/resized arrays, optionally exported files — using `cell`, `random`, `grid`, and `whole_fov` patch modes. |
| Ecosystem   | MorphoBricks — one of several interconnected repos                                                                                                        |
| Position    | Step 1 of 3 in the MorphoBricks pipeline (image patching)                                                                                                 |
| Language    | Python 3.11+                                                                                                                                              |
| Tests       | `python tools/check.py` (pytest, Ruff and the MorphoBricks code rules against `tools/code_rules_baseline.json`, design v0.4 §9); `PYTHONPATH=src python -m pytest -q` for the tests alone |
| Environment | `python -m pip install -e .` (add extras as needed: `.[test]`, `.[notebook]`, `.[torch]`) or `conda env create -f environment.yaml`                       |

Key dependencies: `numpy`, `scipy`, `tifffile`, `imageio`, `pyarrow>=18` (plane histograms schema 6, Spec ADR 0008), and the MorphoBricks bricks `morphobricks-preprocessing` and `morphobricks-normalization` from GitHub at pinned tags (pin set P: normalization at the `main` commit `6180456` (after v0.12.1) and preprocessing at the `main` commit `81e692a` (after the alpha v0.12.0a1), the commit pins replaced by their next tags, after v0.12.1 and v0.12.0; before, preprocessing at the v0.11.3 commit `79c1ea6`; before, normalization at the v0.12.0 commit `b861476` and preprocessing at the v0.11.0 commit `574f4ab`; before, normalization at the v0.11.0 commit `81f6b6c` and preprocessing at the v0.10.1 commit `05e5f3f`; before, normalization `v0.10.0`, schema 6, the tag preprocessing `v0.10.0` pins; preprocessing `v0.10.0`, run manifest version 6, the shared repeat groups, `fit_scaling`, `border_labels` and the ADR 0007 entry pieces; before, normalization `v0.9.0` (Spec ADR 0011: the shared scope words `biological_repeat | fov | plane | patch`, default `biological_repeat`, `image` read as `fov`, and its settings module; before, `v0.8.0`: `time_series`, an underflow fix); preprocessing `v0.9.1` — Spec ADR 0005 steps 2 and 2b: resolver contract v3, `read_objects`, the conversion helpers; v0.6.1 records the verified mask fingerprint; v0.7.0 raises `RunStoppedError` for a stopped run; v0.8.0 reads large tiled images by window, requires `imagecodecs` and refuses TIFF codecs without a measured memory bound, with no format change; v0.9.0 requires normalization `v0.8.0`; v0.9.1 is a patch release: no format change, normalization stays at `v0.8.0`, and the reads CellPatcher uses (`RunInputs.open`, `read_plane`, `read_mask`, `read_objects`) keep their signatures and results) (core, required; normalization is declared at the tag the preprocessing tag pins, owner decision D-h, checked by `tests/test_dependency_pins.py`, except during the ADR 0011 wave: normalization `v0.9.0` is ahead of the `v0.8.0` preprocessing `v0.9.1` pins until preprocessing re-pins, so pip refuses the two together and that test fails until then; histograms, the plane table, plane IDs, pooling and normalization parameters are imported from `morphobricks_normalization`, not from their deprecated preprocessing paths). Optional extras: `ipywidgets`, `matplotlib`, `pillow`, `tqdm`, `joblib`, `jl-hidecode` (notebook extra); `torch` (optional `cellpatcher.torch_dataset` adapter only — never a core dependency); `morphobricks-preprocessing[zarr]` at the same tag (`zarr` extra, formerly `preprocessing`: OME-Zarr images and OME-NGFF label masks).

Current health snapshot (2026-11-19, v0.8.1 release prep: preprocessing `v0.8.0` (`ce1f6c7`) and normalization `v0.7.1` (`fcfaeac`) installed from their tags in a fresh venv, Python 3.13, Linux, editable CellPatcher): `.[test,zarr,notebook]` with CPU `torch` 2.15.0: 3085 passed, 0 skipped (`python tools/check.py` without `PYTEST_ADDOPTS`, one run; code rules and Ruff clean; the smaller extras were not run locally). CI also runs `.[test]` on `windows-latest` (`pytest-windows`): 2980 passed, 42 skipped on #133, every skip an extra that job does not install (zarr, notebook, torch). Preprocessing refuses Z>1 inputs (2-D planes only), so the tests that built Z-stacks use T.

---

## 2. Non-negotiable rules

These rules override other implementation preferences.

* **Changelog.** A PR adds `changelog.d/<branch-or-PR>.<added|changed|fixed|removed>.md`, never edits CHANGELOG.md; the release PR runs `tools/changelog.py assemble VERSION DATE` (`changelog.d/README.md`).
* **Keep the core package coordinate-first.** The pipeline is: (1) generate
  patch regions (`PatchRegion` coordinates + metadata) via a strategy, (2)
  optionally filter regions (on raw values), (3) optionally extract arrays,
  (4) optionally normalize them (`config.normalization`, decision D9 of
  `docs/developer/plan.md`), (5) optionally apply the label mask (cell mode only), (6)
  optionally resize, (7) optionally export. Strategies (`src/cellpatcher/strategies/`) only
  generate coordinates; extraction/export is handled by the pipeline.
* **Keep Torch/DINO/GPU/model-specific logic out of the core package.** The
  optional `cellpatcher.torch_dataset` adapter is the one sanctioned
  exception and must stay optional and model-agnostic.
* **Never rename or repurpose an existing `PatchRegion` field**
  (`patch_id`, `image_id`, `mode`, `condition`, `biological_repeat`, `image_file`,
  `mask_file`, `y0/y1/x0/x1`, `z0/z1`, `t`, `c`, `label_id`,
  `center_y`/`center_x`/`center_z`, `touches_border`, `area_px`,
  `patch_file`, `output_height`/`output_width`, `config_file`, `valid`,
  `reason`, `source_relative_path`, `object_set`, `channel_id`, `channel_ids`). These are exactly the columns written to the exported metadata
  CSV (`save_metadata_csv` in `src/cellpatcher/export.py`, plus the
  computed `height`/`width` convenience columns from `PatchRegion.to_dict()`),
  and downstream repos may already depend on them. New fields may be
  *added* (as optional, default-`None` fields) without violating this rule;
  existing ones may not be renamed or have their meaning changed.
  (`biological_repeat` was renamed from `repeat` with explicit owner
  approval; the old name is refused everywhere since the compatibility
  sweep — see §5.
  The *format* of `patch_id` was changed with explicit owner approval,
  decision D44 of 2026-10-26: it is now built by `cellpatcher.ids` from the
  FOV identity and the patch's own coordinates, never from run order — see
  §5. Its meaning, the patch's unique identifier, is unchanged.)
* **The MorphoBricks-wide `condition`/`biological_repeat`/`technical_repeat`/
  `image_file`/`mask_file`/`patch_file` CSV contract in §5 is now
  implemented** — `run_patching`/`run_folder` populate these
  columns (see §5 for exactly how
  and what still requires explicit caller input). Any further change to
  these columns' meaning, or to how they're populated, is still a
  deliberate, user-approved change (see §8), same as any other shared
  column.
* **Never hard-code machine-specific paths.** Use config dataclasses
  (`CellPatcherConfig` and friends), function arguments, or environment
  variables.
* **Never break public interfaces** without explicit user approval:
  `run_patching`, `run_folder`, the settings functions (`default_settings`, `load_settings`,
  `update_settings`, `save_settings`), config dataclasses, `read_array`, `validate_image_and_mask_folders`, `scan_cell_patch_size`,
  `prepare_image_for_patching`, `iter_image_planes_for_patching`. Other
  repos (and notebooks) import these.
* **Keep public pipeline functionality usable from three contexts:** Jupyter
  notebooks, CLI/script workflows, and as an imported pipeline dependency.
* **Do not copy backend logic into notebooks.** Notebooks
  (`notebooks/CellPatcher/*.ipynb`) must call package APIs (`run_patching`,
  config dataclasses, utility helpers) rather than duplicating patching
  logic inline.
* **Do not import from `references/legacy_patch_generation/`.** It is
  reference/provenance only, not production code.
* **Make the smallest coherent change needed for the task.** Do not perform
  unrelated refactors, dependency upgrades, renames, or formatting changes.
* **Run relevant tests after code changes.** For substantive changes, run
  `PYTHONPATH=src python -m pytest -q` before considering the task complete
  when the environment permits it.
* **Never claim a test or validation command passed unless it was actually
  run successfully.** If something could not be run, say so explicitly.
* **Don't hand-edit `requirements.txt`.** It is generated by
  `.tools/python/merge_requirements.py` from
  `notebooks/CellPatcher/requirements.yaml`; edit the source YAML and
  regenerate instead.

---

## 3. Coding standards

Follow PEP 8 and any formatter/linter configuration present in the repo.

Key rules:

* 4-space indentation
* Descriptive variable names; avoid single-letter names outside obvious loop
  counters
* Blank lines between functions and classes
* Docstrings on public modules, classes, and functions
* Follow the existing quote and formatting style of the repo
* Prefer simple, readable implementations over clever ones
* Comments should explain non-obvious reasoning, constraints, or scientific
  assumptions — do not narrate obvious code

Error handling:

* Raise exceptions with descriptive messages; never fail silently
* Prefer specific exception types over bare `Exception`
* When catching errors, explain what went wrong and, where useful, what the
  caller should do

Design principles:

* Functions should be modular and focused
* Minimise unnecessary coupling and unintended side effects between modules
* Reuse existing utilities and patterns before introducing new ones
* Minimise function complexity; if a function is difficult to reason about,
  split independent responsibilities
* Do not add abstractions for hypothetical future requirements

---

## 4. Repository structure

```text
src/
  cellpatcher/
    __init__.py
    module.py
    submodule/
      __init__.py
      xxx.py

tests/
  test_*.py             # mirrors src/cellpatcher modules
  fixtures/              # small, deterministic TIFF fixtures (see tests/fixtures/readme.md)
  spec_fixtures/         # MorphoBricks-Spec test material, a pinned copy made by the Spec's tools/vendor.py: never edit by hand (PIN.toml, README.md); tests/test_spec_pin.py hashes it

docs/
  advanced/                # the user pages (Spec ADR 0016, decision 97)
    README.md               # documentation map / entry point
    normalization.md        # user guide: normalizing patches with the preprocessing statistics
    quick_start.md, patching_modes.md, api_examples.md,
    preprocessing.md, configuration_reference.md
    normalization_contract.md  # normalization rules (specified; implemented over Milestones 1–5)
  developer/               # the developer pages
    developer_notes.md, labconstrictor-upstream-proposals.md
    plan.md                  # normalization design brief and decisions D1–D16
  assets/                  # doc images

notebooks/
  README.md
  notebook_latest_versions.yaml   # LabConstrictor's index: equals the notebook's current_version
  CellPatcher/
    CellPatcher.ipynb     # calls cellpatcher.notebook_ui only (src/cellpatcher/notebook_*.py)
    requirements.yaml
    CHANGELOG.md          # the package's changelog too (breaking changes, brick migration notes)

tools/                # code standards (design v0.4 §9): check.py, code_rules_baseline.json;
                      # gates/: the Spec's ADR 0014 gates and code_rules.py (vendored, gates.PIN;
                      # never edited here), gates_register.toml, gates_baseline.json

references/
  legacy_patch_generation/   # reference-only; DO NOT import from here

app/                # Colab / conda-constructor packaging (menuinst, installer scripts) — not pipeline code
.tools/               # CI/maintenance tooling (requirements merge, version bump, notebook sync, docs figures) — not pipeline code
  python/generate_docs_figures.py   # regenerates docs/assets/*.png; run automatically by .github/workflows/update_docs_figures.yml
.template_sync/        # LabConstrictor template version (0.1.48) and its migrations; app/, .tools/ and the template workflows are synced by them — see docs/developer/developer_notes.md, "LabConstrictor template", before changing a template file
.github/workflows/cellpatcher_tests.yml   # CellPatcher's CI (code rules, extras matrix, Windows job, CPU-torch job); not a template file

README.md
setup.py
requirements.txt       # GENERATED — do not hand-edit, see .tools/python/merge_requirements.py
requirements_gpu.txt   # GENERATED with requirements.txt (installed on NVIDIA-GPU computers)
environment.yaml
```

CellPatcher-specific conventions:

* **File runs read through a clean preprocessing run** (v0.2.0, CP-2a; design
  v0.4 §6): `run_folder` (its file run, `orchestration.patch_run`)
  needs `common.preprocessing_run` (else
  `no_preprocessing_run` with the preprocessing command). Every run must have a
  published experiment description (Spec ADR 0002 AR10, owner policy of
  2026-11-10): `cellpatcher.run_open.open_run` refuses one without
  (`A_DESCRIPTION_REQUIRED`), on every route; there is no undescribed path, and
  tests build described runs only (`tests/helpers.py`: `preprocess`,
  `run_described`, `make_clean_run`, or preprocessing's `make_described_run` on
  the vendored Spec fixtures). A test's description states each mask's
  representation: `instances` by default, `binary` through
  `representations={type: "binary"}` for a 0/1 sampling region or a 0/1 mask
  of several objects (`check_masks` stops a test that describes such a mask as
  `instances`). `cellpatcher.file_runs`
  opens it with `RunInputs.open` with the image folder/root and masks folder
  given (a moved or copied experiment is checked and read where it is now),
  patches the run's FOVs with their recorded keys, and reads images and masks
  with `RunInputs.read_plane`/`read_mask` (`cellpatcher.run_reading`) in each
  image's own canonical layout (its T, Z, C roles, then Y, X; owner decision of
  2026-11-03, audit A-M1: an axis is in an image's plane choices and `patch_id`
  only if that image has the role, as in MorphoFeature). No CellPatcher-side axis,
  pairing or calibration logic is used for them; `common.image_axes`/`mask_axes`
  other than `"YX"`, labels other than `"single"` and
  `normalization.experiment_root`/`masks_root` are refused with a migration
  message. CellPatcher is a consumer of preprocessing runs with `volume_support = "none"`
  (`morphobricks_consumer.toml`, entry point group `morphobricks.consumers`, Spec ADR 0009; Z-stack plan Z6):
  `RunInputs.check_consumer_file` checks each run against that file on every route that opens one (`run_open.open_run`, `entry._prepare`)
  and refuses a Z-stack with `R_CONSUMER_DIMENSIONS_NOT_ALLOWED` before any read. The run is opened once per call and kept for that call only
  (`cellpatcher.run_session`). Since CP-2b no file is read or paired by
  CellPatcher itself: `validate_image_and_mask_folders(..., preprocessing_run=)`
  returns the run's pairing, lazy delivery of a file run's patches is
  `iter_run_patch_arrays` (`cellpatcher.run_delivery`, through `RunInputs`),
  and `patch_array`/`iter_patch_arrays` take arrays only. `run_config.json` is
  version 2 (`cellpatcher.run_config_file`): `run_config_version` and a
  `preprocessing` section (the run, its manifest's SHA-256, a file run's array
  layout); a file run records no `image_axes`/`mask_axes`/labels; readers
  refuse other versions and a file without one (config JSON files written before v0.10.0 carry
  version 2; settings files are TOML, see "Settings" below). `run_folder(experiment_root=, masks_root=)` say
  where a moved experiment and masks folder are now, and `normalization.experiment_root`/
  `masks_root` say where a moved experiment is for `run_patching` at a CSV
  scope (owner decisions of 2026-11-02).
* `image_axes`/`mask_axes` are explicit and axis-aware (see `axes.py`) for
  in-memory arrays only (canonical, Y before X; an image or mask with X first is
  refused, images since v0.2.0rc1: `axes.refuse_transposed_inputs`).
  Image/mask pairing is the preprocessing run's (its `find_masks`; issue #45,
  owner decision 2026-10-30): TIFF masks named
  `<image>_<type>.tif` or `<type>/<image>.tif`, or an OME-Zarr image's label
  image; `matching.mask_type` picks the type. CellPatcher has no pairing rule
  of its own (`io.pair_masks` was removed in CP-2b); the former matching
  options (`strategy`, `mask_suffixes`, `case_sensitive`,
  `ignore_unrequested_masks`) and matchers (`find_candidate_matches`, ...)
  were removed in v0.1.1 (D86, owner decision 2026-10-31); since the
  compatibility sweep they are plain unknown keywords or keys (`TypeError`).
  The config dataclasses have `slots=True`: setting an unknown attribute
  raises `AttributeError`.
* `scan_cell_patch_size` computes dataset-level patch-size recommendations.
* **Settings (Spec ADR 0011, v0.10.0).** `cellpatcher.settings` has the five functions every
  brick shares (`default_settings(mode=None)`, `load_settings(path_or_mapping=None, mode=None)`,
  `update_settings`, `save_settings`, `request_parameters(settings, mode)`) plus
  `config_from_settings`/`settings_from_config`. The defaults are declared once, in
  `src/cellpatcher/defaults.toml` (package data; `tests/test_settings.py` holds it equal to the config
  dataclasses, and the percentile and scope words equal to normalization's). Sections: `common`
  (`CommonConfig`'s fields plus the sub-tables `filters`, `export`, `extraction`, `matching`,
  `normalization`: only what every mode uses) and all four mode sections (`cell`, `grid`, `random`,
  `whole_fov`: only what that mode uses; the cell-only config fields
  `extraction.apply_mask`/`mask_fill_value` are written `cell.<name>`, `settings.CELL_ONLY`, and reach
  the config in cell mode only), the section `entry` (Spec ADR 0013: `mask_id`, `object_set`,
  `binary_mask_policy`, `settings.ENTRY_KEYS`, cell mode only; keys of `[cell]` until 0.11, refused
  there by `moved_settings` with the line to write, an earlier output's record renamed), with the mode
  as the setting `common.mode` (default `cell`; owner decision of 2026-12-05: one file, every
  setting; a declared setting, so the vendored module reads and writes the whole file). **Every route is the same: load the settings, change what is needed, patch a
  registered run folder** (`run_folder`; `cellpatcher run --settings FILE --set KEY=VALUE` and the
  notebook are wrappers; `run_patching(settings=...)` in memory). Facts of the run
  (`settings.NOT_SETTINGS`: axes, labels, paths, `extract_arrays`, `export.enabled`) are refused in
  a settings file; the border choice is `common.keep_border_objects`. `src/cellpatcher/_brick_settings.py` and its `.PIN` are the Spec's vendored module:
  never edit them, re-vendor with the Spec's `tools/vendor_settings.py`
  (`tests/test_brick_settings_pin.py`). `save_default_config`, `save_config_for_mode`, `load_config`
  and `apply_overrides` were removed (owner decision of 2026-12-05); old config JSON files and every
  `run_config.json` stay readable by `load_settings` forever. `run_config.json` is a run record, not
  a settings file: its format is out of scope of the settings contract.
* `ExtractionConfig.apply_mask` is cell-mode oriented and clears pixels
  outside selected labels before resize/export.
* Patch identity lives in `src/cellpatcher/ids.py` (decisions D44/D45,
  2026-10-26): `patch_id` = `position_id` + object set + plane indices +
  label or rectangle; `position_id` is always filled. Never derive an
  identity from `image_id` (the image's place in the run) or from list
  order; every run refuses duplicate `patch_id` values.
* Cell-mode masks (Stage 2 CP-2, Spec ADR 0002, ADR 0005): an `instances` mask is used as
  given (decision D47: an `instances` mask holding 0 and 1 is one object). **CellPatcher
  labels no mask.** A `binary` mask is an object set only in a described file run, through
  the explicit per-request `CellConfig.binary_mask_policy="connected_components"` (no
  default), passed to the run's resolver (`cellpatcher.run_request`):
  `MaskRequest(matching.mask_id, "objects", policy)`, the mask ID defaulting to the declared
  mask of `matching.mask_type`'s source type. The resolver's contract version must be in
  `SUPPORTED_RESOLVER_VERSIONS` (`{3}`; `RESOLVER_VERSION_UNSUPPORTED` otherwise, from
  normalization's one constructor), checked for every described file run before any pixel read,
  also a grid, whole-FOV or mask-free run that names no channel or mask (it asks with an empty
  `Request`, v0.7.1 CP1). Its refusals (`A_MASK_NOT_INSTANCES`, `A_MASK_UNCHECKED`,
  `A_SCOPE_INCOMPLETE`, `A_VOLUME_NOT_SUPPORTED`) are raised with their codes and messages
  unchanged before any pixel is read. The object set's planes are read with preprocessing's
  `RunInputs.read_objects` (`run_reading.read_fov_objects`), which applies the recorded
  conversion (8-connected, fixed); `run_config.json` copies the resolver's records under
  `mask_conversions`. In memory (`run_patching`, `cell_scan`, the cell strategy) an object
  set is a plain integer NumPy array (`A_MASK_NOT_INSTANCES` from preprocessing's
  `check_object_set` otherwise) and `binary_mask_policy` is refused (`mask_policy`). Regions
  (fraction, random sampling and windowed masks) are checked by normalization's
  `regions.check_region` (`MASK_REGION_INVALID`; floats refused). Labels above the int32
  maximum are refused (`cellpatcher.LabelRangeError`).
* Strategies generate strictly 2D Y/X regions. Z/T stacks become planes
  either with `common.z_policy`/`t_policy` in the pipeline
  (`cellpatcher.planes`; default `"keep"` keeps all planes in each patch;
  CellPatcher combines no planes, issue #83: there is no Z projection policy (`"max"`/`"mean"`/`"sum"`
  are refused for Z since the compatibility sweep; a Z projection is a recorded step of
  morphobricks-preprocessing), an image with more than one Z plane raises `ZStackNotSupportedError`,
  and a file-run image with more than one Z plane is refused with it, as
  preprocessing v0.4.0 already refuses such an experiment)
  or, for in-memory workflows, with the preprocessing helpers; C/Z/T
  handling is otherwise a separate
  preprocessing step (`preprocess.py`, `docs/advanced/preprocessing.md`), not a
  patch mode.
* Whenever `export.enabled=True`, `pipeline.py` also writes
  `run_config.json` (filename: `cellpatcher.RUN_CONFIG_FILENAME`) next to
  `patches.csv` — the full serialized `CellPatcherConfig` for the run, so
  every exported patch is deterministically reproducible from its CSV row
  (`config_file` column) plus that file (see §5).
* Every `patches.csv` has the per-image table `images.csv`
  (`cellpatcher.export.IMAGE_TABLE_FILENAME`) beside it, written by
  `export_patches` and by `run_folder`'s file run; it lists every input
  image, including those without patches (see §5).

Reusable pipeline logic should live in importable modules rather than only
in notebooks where practical.

---

## 5. Inter-repo interfaces

> This section defines the contract between this repo and the rest of the
> MorphoBricks ecosystem. Keep it accurate — other agents and developers
> rely on it.

### Inputs this repo consumes

Since v0.2.0 (CP-2a) folder and tree runs read files only through a clean
preprocessing run (`common.preprocessing_run`, opened with `RunInputs`; see §4 and
`docs/advanced/configuration_reference.md`, "File runs read through the preprocessing
run"): the images, their labels and `position_id`, their roles and their masks
are the run's. A folder mask and a label image of one type for one image are
refused by the preprocessing run (`duplicate_mask`). Since preprocessing v0.4.0rc2
`RunInputs.open` refuses images or masks of the experiment that the run did not record
(`unrecorded_files`): none is left out. Since CP-2b CellPatcher
discovers, pairs and reads no file itself for any run: `validate_image_and_mask_folders`
returns the run's recorded pairing and lazy delivery reads through the run
(`iter_run_patch_arrays`). What the preprocessing run applied: images are found with
its `discover_experiment` (TIFF files and OME-Zarr images), and masks are
paired by its `find_masks`: a TIFF file `<mask type>/<image's folders>/<image name>.tif`
or `<image's folders>/<image name>_<mask type>.tif` in a masks folder outside the
experiment, the image name being its `position_id` (D85), or an OME-Zarr image's own
label image (its type is its name); `config.matching.mask_type` picks the type (None:
the only one). The run checks every image's and mask's axes against its header (design
v0.4 §3; nothing is read transposed) and refuses masks with a channel axis or unnamed
extra axes (one mask type per file, named Z/T axes). Removed in CP-2b:
`common.mask_source`/`mask_label_name` (since the compatibility sweep a config
file holding them, at any value, is refused as `TypeError`), `io.read_image`/`conform_axes`/`read_ngff_mask`, the header-axis checks
(`io.refuse_image_header_axes`, `refuse_mask_header_axes`) and `planes.read_file_plane`.

Two ways to point CellPatcher at input data:

- `run_folder(run_folder, settings=...)` — the one file route (owner decision of 2026-12-05:
  the former `run_patching_pipeline` and `run_patching_condition_repeat_tree` are one internal
  file run, `cellpatcher.orchestration.patch_run`, which tests call with a config) — patches the
  `<condition>/<biological_repeat_YYYY_MM_DD>[/<technical_repeat>]/` layout
  from §6, as the preprocessing run recorded it (its FOV keys; since CP-2a
  nothing is walked by CellPatcher; the level below each condition is the biological repeat). Also accepts a
  condition folder holding images directly with **no biological-repeat
  subfolder**; that case is treated as a single implicit biological repeat,
  labeled `cellpatcher.SINGLE_BIOLOGICAL_REPEAT_LABEL` (`"single"`), consistently
  through input discovery, processing (stamped as `common.biological_repeat`
  on every patch from that condition), and output (its own
  `<output_dir>/<condition>/single/` subfolder, same as an explicit
  biological repeat gets). A root folder holding images directly with
  **no condition subfolders** is likewise one implicit condition and
  biological repeat, labeled `cellpatcher.SINGLE_CONDITION_LABEL`/
  `SINGLE_BIOLOGICAL_REPEAT_LABEL` (both `"single"`), exported to
  `<output_dir>/single/single/`. Any folder that mixes image files with
  subfolders raises `ValueError` rather than guessing, in folder and tree
  runs (the brick's `tiff_outside_leaf` error, since preprocessing v0.3.2), and so
  does every error `discover_experiment` reports (fourth level, case
  conflicts, `single` misuse, duplicate position ids). Empty folders are
  left out with a `UserWarning`. System files and folders are
  ignored with the preprocessing brick's rule (`is_system_name`: dot-names such as
  `.ipynb_checkpoints` and `._img.tif`, `Thumbs.db`, `desktop.ini`, `__MACOSX`). Image/mask
  pairing must be one to one; an ambiguous pair is refused, never resolved by a heuristic.

### Outputs this repo produces

- Patch coordinate/region metadata (`PatchRegion` fields, including the
  shared CSV contract columns below) as a CSV (`save_metadata_csv`, default
  filename `patches.csv`) via `export_patches` / `run_folder`.
- Whenever export is enabled, a companion `run_config.json`
  (`cellpatcher.RUN_CONFIG_FILENAME`) with the full run config — every CSV
  row's `config_file` column names it — so a row plus that file fully
  determine how to reproduce the patch (coordinates, strategy parameters
  including `random.seed`, extraction/resize settings, axes). Version 2 since
  v0.2.0 (CP-2b): `run_config_version: 2` and, when a preprocessing run was read,
  `preprocessing` = {`run`, `manifest_sha256`, and for a folder or tree run
  `layout` (`image`, `mask`)}; a folder or tree run records no
  `common.image_axes`/`mask_axes`/labels (MorphoRelate's `common.image_axes`
  check then reports "not checked"). Readers refuse any other version, and a
  file without one.
- For a file run (`run_folder`, so `cellpatcher run` and the notebook: one route, the same
  files), one `patches.csv` + `run_config.json` pair directly in the output folder, each leaf's
  patch files in `<condition>/<biological_repeat>[/<technical_repeat>]/` below it; `patch_file`
  is the path relative to the CSV (`<condition>/<biological_repeat>[/<technical_repeat>]/<file>`).
  The per-leaf tables of the former tree run were removed (owner decision of 2026-12-05).
- Beside every `patches.csv` (same folder, same `save_metadata_csv`
  switch; once in the output folder for a file run),
  a per-image table `images.csv` with **one row per input image the run
  considered, including images that gave no patch**: `condition`,
  `biological_repeat`, `technical_repeat`, `image_id`, `image_file`,
  `mask_file`, `source_relative_path` (the `patches.csv` names and values),
  `image_height`/`image_width`, `n_patches` (its rows in `patches.csv`),
  `status` (`processed` when `n_patches` > 0; `no_patches` when it was
  patched but none kept; `skipped` when it had no plane to patch),
  `reason` (empty for `processed`; otherwise the step that left no patch:
  the patch mode, the filters or normalization discards), then, appended
  later, `position_id` (the one its patches carry, also for an image
  without patches; always filled since decision D45) and
  `n_regions`/`n_kept`/`n_normalized` (counts after the patch mode, the
  filters and normalization) (v0.1.2's last column `image_read_transposed`
  was removed in v0.2.0, CP-2b). There is no
  `failed` status: a failing image stops the run with an error before any
  table is written. Every `patches.csv` row joins exactly one `images.csv`
  row on `condition`/`biological_repeat`/`technical_repeat`/`image_id`/
  `image_file`, with the same `position_id`. In memory: `PatchingResult.image_records`. Documented in
  `docs/advanced/configuration_reference.md` ("Per-image table").
- Beside `images.csv`, a per-position table `positions.csv`
  (`cellpatcher.export.POSITION_TABLE_FILENAME`; issue #26) with **one row
  per position** (the FOV key `condition`/`biological_repeat`/
  `technical_repeat`/`position_id`, as `RunInputs` gives it), grouping the
  position's source images, planes and channels: `repeat_group`/
  `condition_id`/`technical_repeat_id` (the run's description; a FOV without
  one is refused, `described_run_missing_id`), `n_source_images`, the source paths as JSON arrays (provenance, never
  the key), a `status` (`analysed`, `analysed_no_regions`,
  `all_regions_filtered`, `all_rejected_by_normalization`, `skipped`,
  `partly_skipped`), a `reason`, the summed counts and `schema_version`. It
  never claims a status CellPatcher did not observe: a failing image stops the
  run, and failed or never-discovered acquisitions belong to MorphoFeature's
  acquired-FOV ledger (MorphoFeature#194). In memory:
  `cellpatcher.types.position_records`. Documented in
  `docs/advanced/configuration_reference.md` ("Per-position table").
- Per patch, the geometry a reader of exported arrays needs (appended after
  every earlier `patches.csv` column): `image_height`/`image_width` (the
  source image's Y/X size), `pad_top`/`pad_bottom`/`pad_left`/`pad_right`
  (constant padding per side), `resized` (whether `output_size` changed the
  shape) and `output_axes` (the array's axes; the files carry none).
  Documented in `docs/advanced/configuration_reference.md`.
- Optionally, exported patch arrays as `.npy` or `.tif`/`.tiff` files
  (`save_patch_array`), named by each row's `patch_file` column. A TIFF
  patch is written with an explicit photometric (issue #129): planes
  (`minisblack`, one page per channel) for every patch, RGB only for a patch
  of an `rgb` unit (the image type the run declares, `Fov.image_type`, or in
  memory `image_metadata["image_type"]`/`normalization.image_type="rgb"`;
  never guessed from the shape), and its `channel_ids` in the JSON image
  description (`"channel_ids"`, beside tifffile's `"shape"`). With
  normalization they are float32 normalized values, or with
  `normalization.export_values="raw"` the raw values (source dtype, float32
  when resized or masked) to be normalized on load with the row's
  `Normalization_Offset_<ID>`/`Normalization_Scale_<ID>` columns, by the
  row's `normalization_channels` order (tables written before normalization
  v0.5.0 are refused)
  (`cellpatcher.iter_exported_patches`, `ExportedPatchTorchDataset`). Both
  check the rows' `run_config.json` with `read_patch_table`'s check before
  delivering any patch (issue #141): a named but missing config, several
  names, some rows without one, a malformed or unsupported config, and
  parameter columns with no config are refused (`PatchTableError`), never
  delivered as stored.
- In memory: eager arrays (`common.extract_arrays=True`, within
  `normalization.memory_limit`) or one patch at a time
  (`cellpatcher.iter_patch_arrays`, `PatchTorchDataset`); every delivery mode
  gives the same arrays. The torch adapters never rescale or repeat channels
  unless asked (v0.2.0, CP-4): `PatchTensorConfig.scale_policy` has no default
  (omitted: `TypeError`; `"none"` is the only choice since the compatibility
  sweep removed the deprecated `"auto"`), `channel_policy` defaults to
  `"keep"`, and each item records `channel_repeat`.
- Read back for other bricks (D86): `cellpatcher.read_patch_table(csv)` gives a
  `patches.csv` as typed `PatchRegion` objects plus its `run_config.json`
  (the inverse of `save_metadata_csv`); `cellpatcher.object_sides`/
  `border_labels`/`object_boxes` give object bounding boxes of an instance
  mask, the ones `scan_cell_objects` uses; `cellpatcher.check_patch_bounds`
  checks the rectangles MorphoFeature hands the feature bricks (region masks:
  normalization's `regions.check_region`, Spec ADR 0005) (integers only, non-empty, inside the plane);
  `cellpatcher.context_bounds(bounds, margin, shape)` gives a patch's execution
  window (`WindowRecord`: `context_bounds`, `origin`, `margin_requested`,
  `margin_clipped`, `local_interior`; Spec ADR 0004 EW4/EW5: pure geometry,
  clipped at the plane edge, a negative or non-integer margin refused; see
  `docs/advanced/api_examples.md`).
- Consumed downstream by feature-extraction repos — currently
  [fiberfeatures](https://github.com/CellMigrationLab/fiberfeatures/tree/main)
  (an early starting point, expected to change), and in future by other
  MorphoBricks feature-extraction repos.

### Normalization with the preprocessing brick

**Status: implemented** (Milestones 1–5 and the normalization brick's
CellPatcher follow-ups C1–C5, all merged by 2026-10-29; user guide
`docs/advanced/normalization.md`). The rules are in `docs/advanced/normalization_contract.md`,
the decisions in `docs/developer/plan.md`. With the preprocessing and normalization
bricks (core dependencies, pinned tags in `setup.py`), CellPatcher:

- fills the `source_relative_path` `PatchRegion` field/`patches.csv` column
  in folder and tree runs from each image's path under the root (a linked
  image or folder keeps the link's path, as in the brick; since preprocessing
  v0.4.0rc4 a link must stay inside the experiment folder: `link_outside_folder`);
- opens the preprocessing run that wrote `plane_histograms.parquet` through
  the brick's `RunInputs` (v0.2.0, CP-1: table, design and v0.4
  `run_manifest.json`, all required; `cellpatcher.statistics`) and runs the
  checks of contract §5;
- splits Z/T stacks into planes (`common.z_policy`/`t_policy`) and reads
  OME-Zarr images and OME-NGFF label masks through the preprocessing run (see
  "Inputs" above);
- normalizes patches (`config.normalization`, `cellpatcher.normalization`)
  at the biological-repeat scope (across conditions, by each FOV's
  `repeat_group` from the run's description through `RunInputs`, never the
  derived `experiment_design.csv`; owner answer 3 of 2026-11-10; pooled by
  `"pixels"` or `"conditions"`),
  the fov, plane or patch scope (the shared scope words of normalization v0.9.0, Spec ADR 0011;
  default `biological_repeat` since v0.10.0; `image` is read as `fov` with a `DeprecationWarning` and
  never written; follow-up C2 removed the condition and technical-repeat scopes); per channel for `image_type="fluorescence"`, or
  with R, G and B sharing one offset and scale for `image_type="rgb"`
  (follow-up C3), which must equal the image type the run's description
  declares for each image (`Fov.image_type`, `rgb` or `channels` =
  fluorescence; the declared type wins and a contradicting setting is refused
  naming both, at every scope; CP-4). CellPatcher supports RGB units (P24);
- lets `extraction.split_channels` list the channels to patch by their
  canonical channel IDs only, never by position (owner decision of 13
  November 2026): in a file run those of the run's description, checked by
  `RunInputs.resolve_request` (CP-3), in memory `image_metadata["channel_ids"]`;
  each ID is the C index it has in each image (each split patch's `channel_id`
  names its channel, `patch_id` keeps `c`) (follow-up C5);
- records on every patch of a described run the ID of each channel plane it holds,
  in its own C order (`channel_ids`, `;`-separated in `patches.csv`; issue #125), whatever
  the normalization and splitting settings: a reader matches planes to channels by it,
  never by position.

The notebook offers all of these, with the image type taken from the
run's description by `run_open.run_image_type` (follow-up C4; `Fov.image_type` since CP-4). In summary:

- **Inputs:** CellPatcher reads
  `plane_histograms.parquet` from
  [morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing)
(needed for the biological-repeat, fov and plane scopes), read through the brick's `RunInputs` with its `run_manifest.json` (required since v0.2.0). It discovers no image itself: the run lists them. OME-Zarr images and their
  OME-NGFF `labels/` masks become readable.
- **Outputs:** optional columns appended to `patches.csv` —
  `source_relative_path`, four `normalization_*` columns and one
  `Normalization_Offset_<ID>`/`Normalization_Scale_<ID>` pair per channel ID,
  with `normalization_parameters_version` and `normalization_channels`
  (CellPatcher follow-up C1, normalization brick N41/N42, ADR 0003 HV2; in memory
  `PatchRegion.normalization_parameters`, the brick's `Parameters`) — plus a
  `normalization` config section, a `normalization_inputs` object (with the
  experiment design's name and SHA-256 at the `biological_repeat` scope) and
  `normalization_settings` (the brick's `NormalizationSettings.to_dict()`) in
  `run_config.json`.
- **Channel sets (roadmap G1):** images with different channel sets are patched and
  normalized in one run, matched by channel ID (never by position, never padded or
  dropped); parameters are pooled and applied per ID; each patch keeps its image's
  own C order. A channel only some planes of a fitted group have is `A_SCOPE_INCOMPLETE`
  unless `normalization.partial_channels="planes_with_channel"` (recorded).
- **Reuse:** histograms, pooling, fitting (`fit`, `Parameters.apply`,
  `to_columns`/`from_columns`) and settings are imported
  from `morphobricks_normalization` (`normalization.clip` stays in
  CellPatcher, because the brick never clips), image readers, manifests and messages
  from `morphobricks_preprocessing`; never reimplemented here.

### Shared CSV column contract

Any CSV produced or consumed by this repo that connects to another MorphoBricks
repo **must** include these columns with exactly these names:

| Column       | Type   | Required | Notes                                         |
| ------------ | ------ | -------- | --------------------------------------------- |
| `condition`  | string | Always   | Experimental group label (`cellpatcher.SINGLE_CONDITION_LABEL`/`"single"` when the root folder holds the images directly — see "Inputs" above) |
| `biological_repeat` | string | Always | Biological replicate ID (format: `YYYY_MM_DD`, or `cellpatcher.SINGLE_BIOLOGICAL_REPEAT_LABEL`/`"single"` for a condition with no biological-repeat subfolder — see "Inputs" above). Formerly `repeat` (see "Renamed column" below) |
| `technical_repeat` | string | Optional | Technical repeat within a biological repeat (a well, dish or coverslip); never a biological repeat, which stays in `biological_repeat`. `SINGLE_TECHNICAL_REPEAT_LABEL`/`"single"` when a biological repeat has no technical-repeat subfolders. Constant for every row of one source image |
| `position_id` | string | If needed | Stable spatial acquisition-position ID; all Z/C/T planes from one XY position share it |
| `image_file` | string | Always   | Source image filename; storage provenance, not necessarily the spatial sampling unit |
| `z` or `z0`/`z1` | int | If needed | 0-based Z plane (CellPatcher writes the half-open range `z0`/`z1`, one plane thick) |
| `c`          | int    | If needed | 0-based channel index |
| `t`          | int    | If needed | 0-based time index |
| `mask_file`  | string | If used  | Mask filename; omit column if not applicable  |
| `patch_file` | string | If used  | Patch filename; omit column if not applicable |

Do not silently change the meaning of an existing shared column.

**Folder hierarchy:** `experiment/condition/biological_repeat/technical_repeat/images`.
Levels may be omitted only from the bottom up, and a level's meaning comes
from its position, not its name; a missing level is the value `"single"`
(`SINGLE_CONDITION_LABEL`/`SINGLE_BIOLOGICAL_REPEAT_LABEL`/
`SINGLE_TECHNICAL_REPEAT_LABEL`). CellPatcher reads the `condition`,
`biological_repeat` and `technical_repeat` levels.

**Renamed column (`repeat` → `biological_repeat`):** owner-approved rename
of the `PatchRegion` field, the `CommonConfig` field, the `patches.csv`
column and the `run_config.json` key (also the `ConditionRepeatFolder` attribute); values and folder behaviour are
unchanged. The transition alias was removed in the compatibility sweep
(Spec ADR 0002 AR11 (6)): `repeat=` is a `TypeError`, a `repeat` attribute
or override key is refused, and a `patches.csv` with a `repeat` column is
refused by `read_patch_table` and `ExportedPatchTorchDataset`, never read as
the biological repeat. `read_patch_table` also refuses a table missing any
column CellPatcher writes (nothing is defaulted to None).

**Spatial sampling rule:** one FOV means one independently selected XY acquisition position. `position_id` is the shared identifier when one file does not map 1:1 to one position (for example one TIFF per z-plane or a multi-position container). `image_file` remains file provenance. Z/C/T indices describe observations within a position and never create new spatial FOVs.

**Status for this repo: implemented.** All of these columns are real
`PatchRegion` fields (not just present when exporting) and are written to
`patches.csv` alongside CellPatcher's own richer, reconstruction-oriented
columns: `patch_id`, `image_id`, `mode`, `y0`/`y1`/`x0`/`x1`, `height`/
`width`, `z0`/`z1`, `t`, `c`, `label_id`, `center_y`/`center_x`/`center_z`,
`touches_border`, `area_px`, `output_height`/`output_width`, `config_file`,
`valid`, `reason` (documented in `src/cellpatcher/types.py` and
`docs/advanced/configuration_reference.md`). How each contract column is populated:

- `condition`/`biological_repeat` — either set
  `image_metadata` labels for `run_patching` in memory, or call `run_folder`
  on the run of a `<condition>/<biological_repeat>/` root and let it take both from
  the run per leaf (condition folders without a biological-repeat
  subfolder get `SINGLE_BIOLOGICAL_REPEAT_LABEL`; a flat root gets
  `SINGLE_CONDITION_LABEL` too). Never inferred from paths by
  `run_patching()` itself; a label not given (or `None`) is `"single"`
  in every entry point, as for a missing folder level, so these columns
  are never empty.
- `technical_repeat` — the well, dish or coverslip within the biological
  repeat. A file run (`run_folder`) derives it from an optional
  `<condition>/<biological_repeat>/<technical_repeat>/` level (a
  biological-repeat folder that holds only subfolders) and stamps
  `SINGLE_TECHNICAL_REPEAT_LABEL` (`"single"`) when a biological-repeat
  folder holds its images directly, so it is
  never empty in a tree run; each technical repeat gets its own output
  folder. Otherwise set `CellPatcherConfig.common.technical_repeat`, or per
  image `image_metadata=[{"technical_repeat": ...}, ...]`. `"single"`
  when neither is set. MorphoCoverage treats the
  technical repeat as a sampling unit (it resamples wells before fields),
  so a well must never be written into `biological_repeat`.
- `image_file`/`mask_file` — populated automatically by
  `run_folder` (its file run) from the images and masks the run recorded. `None` for direct
  `run_patching()` calls unless the caller supplies them via
  `image_metadata=[{"image_file": ..., "mask_file": ...}, ...]`.
- `patch_file` — populated automatically by `export_patches`
  (`export.enabled=True`); `None` when a patch isn't exported to a file.
- `position_id` — always filled (owner decision D45, 2026-10-26), in every
  run type: taken from `image_metadata` when supplied (a user-given value
  wins, kept verbatim); otherwise one file is one position, named by the
  **image name without its extension**, computed by
  `morphobricks_preprocessing.discovery.position_id` (MorphoBricks decision
  D85, 2026-10-29, amending D45: `img.ome.tif` gives `img`; no copy of the
  rule here), so every plane and channel patch of one image shares it. It is
  unique within its technical repeat, compared case-insensitively; equal
  file names in two wells are two FOVs through `technical_repeat`. Labels,
  `position_id` and plane indices follow the preprocessing brick's identity
  rules (D86, owner decision D-e: `check_identity_text`,
  `check_plane_index`, `check_identity_case`): no surrounding whitespace, no
  `NA`/`nan`/`none`/`null`/`n/a`/`<NA>`/empty names, integer plane indices
  only, and names of one level differing only in case are refused across
  the run. Labels are checked with its `check_labels` (int32, float masks
  refused, D-b). An
  in-memory image given to `run_patching` with neither a `position_id`
  nor an `image_file` is refused (owner decision, 2026-10-26): never a
  run-order value. A file holding several images or series (OME-Zarr plate,
  multi-series TIFF) is refused however it is read. The
  canonical MorphoBricks FOV key is `condition` + `biological_repeat` +
  `technical_repeat` + `position_id` (MorphoBricks decision D02, 2026-10-26).
- `patch_id` — run-independent (owner decision D44, 2026-10-26), built by
  `cellpatcher.ids`:
  `condition "/" biological_repeat "/" technical_repeat "/" position_id "/"
  [object_set "/"] ["t"NNNN "/"] ["z"NNN "/"] ["c"N "/"] token` (the four
  FOV key fields lead it, so it is unique across a run or tree, D85; never
  parsed: every level is a field of the patch, and `parent_id` is built
  from the square's fields),
  token `label<label_id>` (cell), `grid-y<y0>-x<x0>-h<h>-w<w>` (grid),
  `random-y<y0>-x<x0>-h<h>-w<w>[-n<k>]` (random; `-n` numbers repeated
  draws of one rectangle) or `whole_fov`. Exported file names are
  `sanitize_filename(patch_id)` (`/` → `_`). Formerly
  `<image_id>_<mode>_<index>[_t<NNN>][_z<NNN>][_c<n>]`, which changed with
  the run. Random mode samples each image (plane) with
  `ids.random_seed(random.seed, identity)`: SHA-256 of the compact JSON
  array `["<condition>","<biological_repeat>","<technical_repeat>","<position_id>","t=..","z=..","c=.."]`
  (the whole FOV key, D85; plane indices as integers) combined with the seed in a numpy
  `SeedSequence` (never Python's `hash()`, never the run index), so the
  rectangles do not depend on run order either. Nor on a sampling mask that
  excludes nothing (v0.2.0, matrix finding F8): every draw takes `y0` then `x0`
  from that stream whatever the mask; with `random.min_mask_fraction` unset a draw needs
  one mask pixel (as before), an explicit 0 makes the mask filter no draw, and above 0 the patches are the stream's draws reaching the
  fraction, in order (`cellpatcher.strategies.random`).
- `object_set` — cell mode only: `image_metadata["object_set"]`, else
  `common.object_set`, else in folder/tree runs the canonical mask ID of
  the run's description that the resolver bound (`masks.<ID>`, issue #145;
  never the mask's source type made into a name, and a run that bound none
  is refused), else, in memory only, `"mask"`. Appended as the last
  `patches.csv` column.

Mask/patch columns are always present (never omitted) but hold `None`/empty
when not applicable, rather than the column itself being dropped — simpler
for CSV consumers than a variable-width schema, and not a violation of "must
include these columns."

---

## 6. MorphoBricks pipeline (bigger picture)

MorphoBricks is a multi-repo image analysis system for microscopy data.

The full pipeline across all repos is:

```text
[Step 1] raw_data/ + masks/  →  **[THIS REPO] CellPatcher**  →  patches/
[Step 2] patches/            →  Feature extraction            →  features.csv
[Step 3] features.csv        →  Analysis & applications        →  results/
```

**Global input structure (raw data, produced outside MorphoBricks):**

```text
raw_data/
  <condition>/
    <biological_repeat_YYYY_MM_DD>/    # omit this level entirely for a
      <image_file>.tif                 # condition with only one biological
                                       # repeat -- CellPatcher then treats the
                                       # whole <condition>/ folder as that one
                                       # biological repeat ("single").
                                       # Omit <condition>/ too for a single-
                                       # condition experiment: images
                                       # directly in raw_data/.
      <technical_repeat>/              # optional: one folder per well/dish/
        <image_file>.tif               # coverslip of this biological repeat,
                                       # instead of images directly in the
                                       # biological-repeat folder (then
                                       # "single").

masks/                                 # optional
  <condition>/
    <biological_repeat_YYYY_MM_DD>/
      [<technical_repeat>/]
        <mask_file>.tif
```

CellPatcher's `run_folder` (§5) patches exactly this
layout, including the no-biological-repeat-subfolder, no-condition-subfolder
and technical-repeat-subfolder cases.

**Known repos in the ecosystem:**

| Step | Repo          | Description                                                          | Link                                                        |
| ---- | ------------- | --------------------------------------------------------------------- | ------------------------------------------------------------ |
| 0 (optional) | morphobricks-preprocessing | Folder and metadata validation, per-plane intensity histograms (`plane_histograms.parquet`) and normalization methods; used by CellPatcher's planned normalization (§5) | https://github.com/CellMigrationLab/morphobricks-preprocessing |
| 1    | CellPatcher   | Image patching                                                       | https://github.com/CellMigrationLab/CellPatcher              |
| 2    | fiberfeatures | Feature extraction (starting point; many more feature-extraction repos expected over time) | https://github.com/CellMigrationLab/fiberfeatures/tree/main  |
| 3    | BioExplainer  | Downstream analysis / XAI (initial version; not yet updated to follow the standards in this document) | https://github.com/CellMigrationLab/BioExplainer             |

Note: `fiberfeatures` and `BioExplainer` are early/initial versions and are
not yet aligned to the shared CSV contract in §5 — do not assume interface
stability with them without checking their current state first. Add rows
here as new feature-extraction/analysis repos are created.

---

## 7. Glossary

| Term            | Definition                                                                                       |
| --------------- | ------------------------------------------------------------------------------------------------- |
| Condition       | An experimental group (e.g. `treated`, `control`). A `PatchRegion`/CSV column in CellPatcher, set via `CellPatcherConfig.common.condition` or taken per folder from the run by `run_folder` (§5) |
| Biological repeat | A biological replicate, identified by date: the shared column `biological_repeat` (formerly `repeat`, now refused). Same status as Condition above (`common.biological_repeat`); see also Single repeat |
| Technical repeat | A well, dish or coverslip within a biological repeat: the optional shared column `technical_repeat` of the MorphoBricks contract (§5), derived from a `<condition>/<biological_repeat>/<technical_repeat>/` folder level or set via `common.technical_repeat`/`image_metadata`; `"single"` when a biological repeat has no such level |
| Single repeat    | A condition with no biological-repeat subfolder — `<condition>/<image files>` instead of `<condition>/<biological_repeat>/<image files>`. `run_folder` treats it as one implicit biological repeat, labeled `cellpatcher.SINGLE_BIOLOGICAL_REPEAT_LABEL` (`"single"`) (§5, §6). Likewise, images directly in the root folder are one condition labeled `cellpatcher.SINGLE_CONDITION_LABEL` (`"single"`) with a single biological repeat |
| Patch           | A sub-region cropped from a microscopy image                                                      |
| Mask            | Instance-label image marking objects (each non-zero integer value one object), used in `cell` mode; `binary` masks need the explicit `binary_mask_policy="connected_components"` in a file run (applied by preprocessing's `RunInputs.read_objects`) |
| Feature         | A numeric descriptor extracted from a patch or image (produced downstream, e.g. by fiberfeatures)  |
| Patch mode      | One of `cell`, `random`, `grid`, `whole_fov` — determines how `PatchRegion` coordinates are generated |
| `PatchRegion`   | Coordinate-first descriptor of a single patch and its metadata (`src/cellpatcher/types.py`)        |
| `apply_mask`    | `ExtractionConfig` option that clears pixels outside the selected label before resize/export (cell mode) |
| `image_axes` / `mask_axes` | Explicit axis labels for images/masks, used by axis-aware matching and preprocessing (`axes.py`) |

---

## 8. When to ask before acting

Ask the user before:

* Renaming or restructuring any public function or class
* Adding a new required dependency
* Changing any output format, file structure, or `PatchRegion`/metadata CSV
  columns
* Changing the shared MorphoBricks CSV column contract in §5 (e.g. how
  `condition`/`biological_repeat`/`image_file`/`mask_file`/`patch_file` are populated
  or what they mean) — the contract itself is now implemented, but further
  changes to it still need approval like any other shared column
* Changing which notebook version (`CellPatcher.ipynb` / `_v2` / `_v3`) is
  presented as the preferred path
* Modifying anything in `__init__.py` that affects the public API
* Making changes that would require updates in other MorphoBricks repos
  (e.g. fiberfeatures, BioExplainer)
* Making a change that could materially alter scientific interpretation
* Performing destructive or difficult-to-reverse operations

Do not ask for permission to:

* Write or update tests
* Add appropriate docstrings or comments
* Fix clear bugs in private functions
* Improve error messages
* Run tests, linting, or other validation
* Make small internal changes clearly required by the requested task

For minor ambiguity, first inspect the repository, tests, documentation, and
similar existing implementations. Prefer the most conservative reversible
interpretation rather than stopping unnecessarily.

When finishing a substantive task, briefly report:

* what changed
* what tests or validation were actually run
* any important assumptions, limitations, or unresolved issues
