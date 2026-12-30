# Proposals for the LabConstrictor template

> See also: [Developer notes, "LabConstrictor template"](developer_notes.md#labconstrictor-template)

CellPatcher changed some [LabConstrictor](https://github.com/CellMigrationLab/LabConstrictor) template files; the
table of changes, with the reasons, is in the developer notes. If the template adopts these proposals, CellPatcher
can drop its changes at the next sync. **Nothing has been sent**: the owner decides which to send.

| Where | Proposal |
|---|---|
| `bump_version.py`, `release_constructor.yml` | Skip the installer jobs for a GitHub pre-release. Refuse `a`, `b` and `rc` versions with that reason before any file is changed: today `v0.2.0rc1` stops with `Version must look like X.Y.Z`, which reads like a bug. Optionally, a setting for apps that do want such installers |
| `post_install.sh`, `.bat` | A setting for the app's own package: its extras, and whether to install its dependencies (default: today's `--no-deps`). With dependencies, keep build isolation, or pip stops with `Cannot import 'hatchling.build'` |
| `bump_constructor.py` | List the package data under `src/` too, or the files that `setup.py` names in `package_data`: today only `*.py` files reach the installed app |
| `sync_template.yml` | Leave the weekly schedule to the app, for example with a repository variable checked by the job |
| `.template_sync` | A file where an app lists the template files it changed, with reasons; a migration leaves those unchanged and says what it would have done. Every migration that replaces a whole file first checks that it is a known template version |
| `.github/workflows/` | Say which workflow files the template owns, and never touch another. Rename the template's own `tests.yml`, a name an app would choose. Optionally, a hook in the release workflow for an app's own checks |
| Migration 0.1.10 | Keep an empty launcher icon: it writes `app/logo/<name>_logo.*`, files that do not exist |
| Migration 0.1.5 | It creates an empty `requirements_gpu.txt`, which a computer with an NVIDIA GPU then installs instead of `requirements.txt`. Run the merge in the migration, or copy `requirements.txt` |
| `merge_requirements.py` | Write repository-relative paths in the header of `requirements.txt`, not the machine's |
| `.tools/requirements.txt` | Pin `uv` 0.13.4 or later (GHSA-hq85-5cpj-mr62) |
