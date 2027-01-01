"""``docs/output-tables.md`` fits the code, and the join it and the guide give works on a run."""

from __future__ import annotations

import os
import re
import runpy
import shutil
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from cellpatcher import load_settings, run_folder
from tests.fixtures.helpers import REAL_TIFF_IMAGE_PATH, REAL_TIFF_LABELS_PATH
from tests.helpers import preprocess

ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("output_tables", ROOT / "tools" / "output_tables.py")
output_tables = module_from_spec(SPEC)
SPEC.loader.exec_module(output_tables)

MARKER = "<!-- usage: join-tables -->"


def test_the_page_of_the_columns_is_up_to_date() -> None:
    """A new or removed column, or an edit of the page by hand, fails here: run ``tools/output_tables.py``."""
    assert output_tables.PAGE.read_text(encoding="utf-8") == output_tables.page()


def test_a_column_without_a_meaning_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The page cannot be written while the code has a column that it does not describe."""
    monkeypatch.setattr(output_tables.types, "IMAGE_TABLE_COLUMNS", (*output_tables.types.IMAGE_TABLE_COLUMNS, "new"))
    with pytest.raises(ValueError, match="without a meaning \\['new'\\]"):
        output_tables.page()


def test_the_guide_joins_the_tables_of_two_repeats(tmp_path: Path) -> None:
    """Two repeats give two ``image_0000``: the guide's block keeps one row per patch, each with its own image."""
    for repeat in ("rep1", "rep2"):
        image_folder = tmp_path / "experiment" / "ctrl" / repeat
        mask_folder = tmp_path / "masks" / "cells" / "ctrl" / repeat
        image_folder.mkdir(parents=True)
        mask_folder.mkdir(parents=True)
        shutil.copyfile(REAL_TIFF_IMAGE_PATH, image_folder / "demo.tif")
        shutil.copyfile(REAL_TIFF_LABELS_PATH, mask_folder / "demo.tif")
    run = preprocess(tmp_path / "experiment", masks=tmp_path / "masks", output=tmp_path / "run")
    output = Path(run_folder(run, tmp_path / "out", settings=load_settings()).output)
    page = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    block = re.search(re.escape(MARKER) + r"\n```python\n(.*?)\n```\n", page, re.S)[1]
    script = tmp_path / "join.py"
    script.write_text(block.replace('"my_output_folder"', repr(str(output))), encoding="utf-8")
    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        found = runpy.run_path(str(script))
    finally:
        os.chdir(cwd)
    images, joined = found["images"], found["joined"]
    assert images["image_id"].tolist() == ["image_0000", "image_0000"]
    assert len(joined) == len(found["patches"]) == 4 and joined["n_patches"].tolist() == ["2"] * 4
    assert joined["biological_repeat"].tolist() == ["rep1", "rep1", "rep2", "rep2"]
    assert set(joined["repeat_group"].dropna()) and found["array"].ndim >= 2
