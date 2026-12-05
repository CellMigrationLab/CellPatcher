Settings files written by CellPatcher v0.10.0 (the released format before `common.mode`):

- `template_cell.toml`: `cellpatcher settings -o FILE --mode cell`
- `template_grid_run_folder.toml`: `cellpatcher settings -o FILE --mode grid --run-folder RUN`
  (with its `<CHOOSE: ...>` placeholders)
- `settings_used_grid.toml`: the `settings_used.toml` of a v0.10.0 grid output

Written by the v0.10.0 tag, never edited: `tests/test_settings.py` checks that they still load.
