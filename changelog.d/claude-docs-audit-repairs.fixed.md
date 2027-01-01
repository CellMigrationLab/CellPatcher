- The documentation says which columns identify an image (`image_id` is not unique) and joins the three tables in one
  example. A new page, `docs/output-tables.md`, made from the code, gives every column's meaning and unit.
- It no longer says that every column is always in `patches.csv`, that a biological-repeat scaling keeps the
  differences between conditions of unpaired repeats, or that a per-image scaling corrects illumination.
- The README's quick start names the mask type, so that it runs on the example data, and the guide says how to give
  `positions.csv` to MorphoCoverage 0.5.1.
