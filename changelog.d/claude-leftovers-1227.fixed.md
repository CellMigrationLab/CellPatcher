- A settings sub-table given only in part (`[common.normalization]`, and likewise `export`,
  `extraction`, `filters` and `matching`) is recorded in `morphobricks_entry.json` and
  `settings_used.toml` with the keys you gave, not with the program's values added to them. The run
  computes the same values; an output made before with such a partial sub-table is not reused.
- The notebooks ask for the preprocessing notebook version 0.11.3 or later (it was "0.5").
