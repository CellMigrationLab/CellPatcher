- `run_config.json` records the CellPatcher that wrote it under `code.cellpatcher`: its version, commit
  (when the install records one) and verified identity, in the form of preprocessing's records (#148).
  `run_config_version` stays 2, files without it are read as before, and nothing else changes.
