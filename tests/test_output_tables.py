"""``docs/output-tables.md`` fits the code, and the join it and the guide give works on a run."""

from __future__ import annotations

import csv
import os
import re
import runpy
import shutil
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from cellpatcher import load_settings, run_folder, update_settings
from tests.fixtures.helpers import REAL_TIFF_IMAGE_PATH, REAL_TIFF_LABELS_PATH
from tests.helpers import preprocess

ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("output_tables", ROOT / "tools" / "output_tables.py")
output_tables = module_from_spec(SPEC)
SPEC.loader.exec_module(output_tables)

MARKER = "<!-- usage: join-tables -->"


def _run(tmp_path: Path, repeats: tuple[str, ...]) -> Path:
    """Preprocess the demo image and its masks as one condition with *repeats*; return the run folder."""
    for repeat in repeats:
        image_folder = tmp_path / "experiment" / "ctrl" / repeat
        mask_folder = tmp_path / "masks" / "cells" / "ctrl" / repeat
        image_folder.mkdir(parents=True)
        mask_folder.mkdir(parents=True)
        shutil.copyfile(REAL_TIFF_IMAGE_PATH, image_folder / "demo.tif")
        shutil.copyfile(REAL_TIFF_LABELS_PATH, mask_folder / "demo.tif")
    return preprocess(tmp_path / "experiment", masks=tmp_path / "masks", output=tmp_path / "run")


def test_the_page_of_the_columns_is_up_to_date() -> None:
    """A new or removed column, or an edit of the page by hand, fails here: run ``tools/output_tables.py``."""
    assert output_tables.PAGE.read_text(encoding="utf-8") == output_tables.page()


def test_a_column_without_a_meaning_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The page cannot be written while the code has a column that it does not describe."""
    monkeypatch.setattr(output_tables.types, "IMAGE_TABLE_COLUMNS", (*output_tables.types.IMAGE_TABLE_COLUMNS, "new"))
    with pytest.raises(ValueError, match="without a meaning \\['new'\\]"):
        output_tables.page()


@pytest.mark.parametrize("empty", [("", "-"), ("A meaning", " ")])
def test_an_empty_meaning_or_unit_is_refused(monkeypatch: pytest.MonkeyPatch, empty: tuple[str, str]) -> None:
    """A row of the page never has an empty cell."""
    monkeypatch.setattr(output_tables, "IMAGES", [(("image_id",), *empty), *output_tables.IMAGES])
    with pytest.raises(ValueError, match="empty meaning or unit"):
        output_tables.page()


def test_a_run_writes_the_listed_tables_and_columns(tmp_path: Path) -> None:
    """A cell run with normalization writes exactly the page's files and columns, ``<...>`` filled in."""
    run = _run(tmp_path, ("rep1",))
    settings = update_settings(load_settings(), {"common": {"normalization": {"enabled": True, "scope": "fov"}}})
    output = Path(run_folder(run, tmp_path / "out", settings=settings).output)
    listed = {file: columns for file, columns, _ in output_tables.tables()}
    assert {path.relative_to(output).as_posix() for path in output.rglob("*.csv")} == set(listed)
    found = {}
    for file in listed:
        with open(output / file, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            found[file], first = list(reader.fieldnames), next(reader)
        if file == "patches.csv":
            channels = sorted(first["channel_ids"].split(";"))
            start = listed[file].index("Normalization_Offset_<ID>")
            pairs = [f"Normalization_{kind}_{channel}" for channel in channels for kind in ("Offset", "Scale")]
            listed[file] = listed[file][:start] + pairs + listed[file][start + 2 :]
            listed[file][-1] = "mask_fraction_own_object"
    assert found == listed


def test_the_guide_joins_the_tables_of_two_repeats(tmp_path: Path) -> None:
    """Two repeats give two ``image_0000``: the guide's block keeps one row per patch, each with its own image."""
    run = _run(tmp_path, ("rep1", "rep2"))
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
