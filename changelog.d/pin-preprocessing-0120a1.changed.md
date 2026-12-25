- `setup.py` (the core dependency and the `zarr` extra) pins morphobricks-preprocessing to the alpha
  v0.12.0a2 (was v0.11.3) and normalization to the alpha v0.13.0a1 (was v0.12.1). Patches and tables are unchanged. A run folder's record names the new version, so an output
  made with the earlier one is not reused. Run folders made by preprocessing v0.11 are refused: run preprocessing
  again.
