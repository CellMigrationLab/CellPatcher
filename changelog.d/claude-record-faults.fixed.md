- **The default patch mode is recorded as a default.** A settings file without `common.mode`, with
  `--set cell.patch_size=40` or a `[cell]` section, recorded `cell` as given; `check` now lists it
  and `settings_used.toml` marks it `# default`. The patches are the same, and an existing output
  is reused as before.
