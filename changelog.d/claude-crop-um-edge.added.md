- A cell run on a run folder says how many objects have a crop that reaches over the edge of the image, and whether that
  part is filled, or the crop is smaller (and, with `output_size`, resized to another scale). The count is in `run_config.json` under `crops_over_edge`. Nothing is left out
  and no patch changes. New for other programs: `reaches_over_edge` and `over_edge_texts`.
