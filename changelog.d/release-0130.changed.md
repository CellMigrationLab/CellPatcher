- **Run folders made by preprocessing 0.11 are refused:** run preprocessing 0.12 again. CellPatcher needs
  morphobricks-preprocessing 0.12.0 and morphobricks-normalization 0.13.0. Outputs of CellPatcher 0.12 are not reused.
- **Random patches change for some runs.** Random mode on a run folder samples the whole image unless a mask is named:
  it samples inside a mask only when `common.matching.mask_type` is set or `random.min_mask_fraction` is above 0. Before,
  it sampled inside the masks whenever the run had some, an image with an empty mask gave no patches, and a run with two
  mask types was refused. A run that has masks and names none now says so. To get the earlier patches back, set
  `common.matching.mask_type`. Runs without masks, and runs that set either setting, give the same patches as before.
- **`--set` takes strict TOML: text needs its quotes.** `--set common.mode=grid` no longer works; write
  `--set 'common.mode="grid"'`, as the refusal shows. A key set twice, or whole and in part, is refused, and so are
  values that no settings file can hold (a date, `nan`, `inf`).
- The old scope word `image` is refused: write `fov`.
- A setting you leave out is recorded with the source `brick_default` (before: `given`). `check` lists these defaults,
  `settings_used.toml` marks them `# default`, and a sub-table given in part, such as `[common.normalization]`, is
  recorded with the keys you gave. Values do not change.
- NumPy 2.0 or newer is needed (before, no minimum was stated). Python 3.11 to 3.14 is supported.
- Faster, with the same patches: finding the objects of cell masks, normalization with `scope = "patch"` on images with many
  cells, and resizing patches of several channels. A run folder is opened and checked once per run.
- The installers use LabConstrictor template 0.1.48: the launcher opens without the tabs of earlier sessions, and
  the Windows uninstaller stops the running app first.
