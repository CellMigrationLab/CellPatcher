# Documentation map

Use this page as the entry point for package documentation. It is the index of the detailed pages; the
entry guide, [How to use CellPatcher](../usage.md), installs CellPatcher and patches a first run folder in
Python.

## How to start

1. Preprocess the experiment with the
   [MorphoBricks preprocessing brick](https://github.com/CellMigrationLab/morphobricks-preprocessing).
   This gives a run folder, by default `<experiment>_MorphoBricks_Preprocessing`. CellPatcher reads
   every image and mask through it.
2. Write the settings file and change what you need: `cellpatcher settings -o cellpatcher.toml`
   (add `--mode grid` for another patch mode).
3. Patch the run folder: `cellpatcher run RUN_FOLDER --settings cellpatcher.toml`. The notebook
   `notebooks/CellPatcher/CellPatcher.ipynb` and `cellpatcher.run_folder(RUN_FOLDER, settings=...)`
   in Python make the same call.

The output goes to `<run folder>__cellpatcher`. See [Quick start](quick_start.md) for the details, and
[Workflow, settings and installation](workflow.md) for the command line, the settings file and the
installation from a clone.

## Which page to read

1. **New to CellPatcher?** Read the entry guide, [How to use CellPatcher](../usage.md), then [Quick start](quick_start.md).
2. **Choosing a patch strategy?** Read [Patching modes](patching_modes.md).
3. **Need concrete snippets?** Read [API examples](api_examples.md).
4. **Working with Z/T/C data?** Read [Preprocessing](preprocessing.md).
5. **Normalizing intensities?** Read [Normalization](normalization.md).
6. **Need full field-by-field options?** Read [Configuration reference](configuration_reference.md).
7. **Contributing or maintaining docs/backend?** Read [Developer notes](../developer/developer_notes.md).
8. **Reviewing the normalization design?** Read the [Plan](../developer/plan.md) and the [Normalization contract](normalization_contract.md).
9. **Proposing template changes?** Read the [LabConstrictor upstream proposals](../developer/labconstrictor-upstream-proposals.md).


## Relationship between pages

The user pages are in `docs/advanced/`, the developer pages (`developer_notes.md`,
`labconstrictor-upstream-proposals.md`, `plan.md`) in `docs/developer/`, and the figures in `docs/assets/`.

- **../usage.md**: the entry guide: installation, a first run folder patched in Python, checks and troubleshooting.
- **workflow.md**: the command-line workflow, the Python API at a glance, the settings file and the installation from a clone.
- **quick_start.md**: shortest practical path, minimal setup + runnable examples.
- **patching_modes.md**: conceptual mode selection and common pitfalls.
- **api_examples.md**: copy/paste patterns for common workflows.
- **preprocessing.md**: explicit 2D-plane prep for multidimensional arrays.
- **normalization.md**: user guide to normalizing patches with the MorphoBricks preprocessing statistics (scopes, methods, outputs, delivery, messages).
- **configuration_reference.md**: exhaustive config and field behavior reference.
- **developer_notes.md**: architecture and maintenance guidance for contributors, including how the LabConstrictor template is synced.
- **labconstrictor-upstream-proposals.md**: what CellPatcher changed in LabConstrictor template files, proposed for the template.
- **plan.md**: design brief for normalization and preprocessing integration, with the recorded design decisions.
- **normalization_contract.md**: the exact normalization rules (inputs, checks, scopes, columns, configuration); implemented over Milestones 1–5.
