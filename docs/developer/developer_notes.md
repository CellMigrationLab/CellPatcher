# Developer notes

> See also: [AGENTS.md](../../AGENTS.md) (the rules) · [Docs map](../advanced/README.md) · [Decisions](plan.md)

## One core, every route

CellPatcher is coordinate-first: strategies (`src/cellpatcher/strategies/`) generate `PatchRegion` metadata only.
The pipeline then filters (raw values), extracts, normalizes, applies the label mask (cell mode), resizes and
exports. Every file route runs the same code:

```text
cellpatcher run / the notebook / cellpatcher.run_folder
  → entry.run_folder             (settings, output folder, morphobricks_entry.json)
  → orchestration.patch_run      (opens the preprocessing run, every leaf, writes the tables)
  → file_runs.patch_fovs         (reads each image through RunInputs, in its own layout)
  → the pipeline of run_patching (pipeline._patch_planes)
```

The command line (`cellpatcher.cli`) and the notebook's export (`cellpatcher.notebook_session`) only build
settings and call `run_folder`. The notebook's preview patches one image with `file_runs.patch_fovs` and the config
that the export runs (`entry.config_for`). `pipeline.run_patching` runs the same `_patch_planes` on arrays. Tests
that need the patches of a file run in memory call `orchestration.patch_run` with a config.

**Patch finishing.** Every delivery finishes each patch with `delivery.finish_patch` (crop, take the split channel,
normalize, apply the mask, resize): the pipeline, `iter_patch_arrays`, `iter_run_patch_arrays` and the Torch
datasets. Change a finishing step there, never in a caller.

**Settings.** The defaults are declared once, in `src/cellpatcher/defaults.toml` (`tests/test_settings.py` holds it
equal to the config dataclasses). `_brick_settings.py` and its `.PIN` are the Spec's vendored module: never edit
them, re-vendor with the Spec's `tools/vendor_settings.py`.

## Checks before a pull request

```bash
python tools/check.py           # pytest, Ruff, the code rules and the gates
python tools/check.py --rules   # the same without pytest
```

- The code rules (`tools/gates/code_rules.py`) and the ADR 0014 gates are vendored from the Spec in `tools/gates/`
  (`tools/gates.PIN`): never edit them here; a fix goes to the Spec, then CellPatcher re-pins. The register is
  `tools/gates_register.toml`; its format is in [tools/gates/README.md](../../tools/gates/README.md).
- `tools/code_rules_baseline.json` and `tools/gates_baseline.json` hold the existing findings and may only shrink
  (`--update-baseline` lowers the first). New and moved code must comply.
- **Run the gates on Python 3.11**, as CI does, and lower the baselines only there, until MorphoBricks-Spec issue
  #103 is fixed: 3.12 and later count the duplicate sizes differently. `tools/check.py` warns on any other Python.
- CI (`cellpatcher_tests.yml`) runs the rules, the Spec pin check, pytest with `.[test]`, `.[test,zarr]` and
  `.[test,zarr,notebook]`, `.[test]` on Windows, and `.[test,zarr,notebook]` with CPU `torch` pinned
  (`TORCH_VERSION`), where no test may be skipped. To raise torch, change `TORCH_VERSION` and run the gate with that
  version.

The demo pair `tests/fixtures/cellpatcher_demo_image.tif` and `cellpatcher_demo_labels.tif` is for tests and
examples, not for benchmarks or biological conclusions. The documentation figures are made from it:

```bash
PYTHONPATH=src python .tools/python/generate_docs_figures.py
```

## Notebooks

- A notebook calls the package, one step per cell, and holds no patching logic. The pages are
  `cellpatcher.notebook_ui` and `notebook_form`; the actions are `cellpatcher.notebook_session`, which has no widgets
  and is tested without them. The strategy examples are `cellpatcher.notebook_examples`, the PyTorch notebook
  `cellpatcher.notebook_torch` with its action in `cellpatcher.torch_session`, and the before/after views
  `cellpatcher.normalization_review`.
- The three notebooks share their first cell, except its title, `notebook_name`, `EXTRAS` and `INTERFACE`: change
  all three together. It warns, and still starts, when the installed CellPatcher has another version than the
  notebook's `current_version` (issue #136); it compares versions, never commits, because the desktop app and a
  checkout have none.
- Portability (`.tools/docs/notebook_portability.md`): `# @title` first on every code cell; Colab-only code only
  inside `if "google.colab" in sys.modules:`; no magics and no `/content` path outside it.
- `tests/test_notebook_file.py` checks all this and runs each notebook in a local kernel (the PyTorch notebook only
  with `torch` installed). It needs an editable install.
- Strip outputs before committing.

**Before tagging a release**, set the new version as `RELEASE_TAG` and `current_version` in every notebook's first
cell, in `notebooks/notebook_latest_versions.yaml`, in `setup.py` and in `__version__`.

## Installers

They are built at a final release, never for a release candidate. CI cannot run an installer, so before a release's
installers are announced, install them on **Windows, macOS and Linux**, on a computer without CellPatcher (owner
decision of 2026-11-02, for v0.2.0; [issue #81](https://github.com/CellMigrationLab/CellPatcher/issues/81)). Check that:

1. the installer finishes without an error (on failure, `<install folder>/menuinst_debug.log` says which step stopped);
2. the CellPatcher shortcut launches JupyterLab;
3. `import cellpatcher` works in the app's Python (`<install folder>/bin/python`, or `python.exe` on Windows), and
   `cellpatcher.__file__` is in that environment;
4. `Welcome.ipynb` and the notebooks it links open in the app;
5. `import morphobricks_preprocessing, morphobricks_normalization, zarr` works there too.

Record the operating systems and versions tested in the release notes.

## LabConstrictor template

The installers, the release and notebook workflows and `.tools/` come from the
[LabConstrictor](https://github.com/CellMigrationLab/LabConstrictor) template, at the version in
`.template_sync/manifest.yaml`. `publish_pypi.yml` does nothing here: it runs only when the repository variable
`PYPI_PUBLISH` is set, and CellPatcher is not on PyPI.

**To sync**, run the workflow **Sync with Template Repository** by hand
([setup and token](../../.tools/docs/template_synchronization.md)). It runs the template's migrations and opens a pull
request. Read its output and diff: a migration leaves a file it does not recognise unchanged and says so. Then run
`python tools/check.py`: `tests/test_installers.py` and `tests/test_ci_workflow.py` fail when a sync drops one of
the changes below.

**CellPatcher's own files**, which a sync leaves alone: `.github/workflows/cellpatcher_tests.yml`,
`.github/workflows/update_docs_figures.yml`, `.tools/python/generate_docs_figures.py`, and
`.github/workflows/spec-freshness.yml` (maintained in MorphoBricks-Spec).

**CellPatcher's changes to template files**, each guarded by a test and
[proposed upstream](labconstrictor-upstream-proposals.md):

| File | Change | Why | Guard |
| --- | --- | --- | --- |
| `.tools/python/bump_version.py` | refuses `a`/`b`/`rc` versions before changing anything | no installer for a release candidate | `test_no_installer_is_built_for_a_release_candidate` |
| `app/bash_bat_scripts/post_install.sh`, `.bat` | `pip install "<app>[zarr]"`, with dependencies and build isolation (the template passes `--no-deps --no-build-isolation`) | the bricks are dependencies in `setup.py`, not in `requirements.txt`, and pip builds them with `hatchling`, which the app's environment does not have | `test_post_install_installs_the_package_with_its_dependencies_and_the_zarr_extra` |
| `.github/workflows/sync_template.yml` | `workflow_dispatch` only, no `schedule:` | syncs are run by hand (owner decision of 2026-11-02) | `test_the_template_sync_runs_only_by_hand` |
| `.tools/python/bump_constructor.py` | also lists the package data under `src/` (every file but Python sources, caches, `*.egg-info` and hidden files) | the app installs the package from the listed copies, and `cellpatcher.settings` needs its `defaults.toml` and `_brick_settings.PIN` | `test_the_installer_ships_the_package_data` |
| `.tools/requirements.txt` | `uv` 0.13.4 (the template pins 0.13.3) | GHSA-hq85-5cpj-mr62: older versions trust a certificate authority whose keys were stolen | `test_the_lock_files_are_not_written_by_a_uv_that_trusts_a_compromised_certificate_authority` |
| `app/menuinst/notebook_launcher.json` | `"icon": ""` on every platform | CellPatcher has no logo; a migration names files that do not exist | `test_the_launcher_names_no_icon_file_the_repository_does_not_have` |

`construct.yaml`, `environment.yaml`, `requirements*.txt` and `notebooks/README.md` are written by the template's
scripts: do not edit them by hand.
