- `object_boxes` (so cell mode, `scan_cell_objects` and `object_sides`) finds the boxes and areas of
  ordinary cell masks two to three times faster and with less memory, without sorting every object pixel.
  Masks with little foreground, many tiny objects, or very large or sparse label numbers are still
  sorted. Results are unchanged (#153).
