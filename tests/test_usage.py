"""``docs/usage.md`` works as written: its first analysis runs on a run folder (Spec ADR 0016 S2).

The ``<!-- usage: first-analysis -->`` block is read from the page and run as a script on the
repository's demo pair (a 1024 x 1024 image and its 10-object instance mask), preprocessed as in
``tests/test_routes_demo_image.py``. Its one placeholder, the run folder
``"my_experiment_MorphoBricks_Preprocessing"``, is replaced by that folder's path; nothing else of
the block is changed.
"""

from __future__ import annotations

import os
import re
import runpy
import shutil
from pathlib import Path

from tests.fixtures.helpers import REAL_TIFF_IMAGE_PATH, REAL_TIFF_LABELS_PATH
from tests.helpers import preprocess

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "usage.md"
MARKER = "<!-- usage: first-analysis -->"
PLACEHOLDER = '"my_experiment_MorphoBricks_Preprocessing"'


def first_analysis() -> str:
    """Return the python block directly below the guide's first-analysis marker."""
    text = PAGE.read_text(encoding="utf-8")
    match = re.search(re.escape(MARKER) + r"\n```python\n(.*?)\n```\n", text, re.S)
    assert match is not None, f"{PAGE.name} has no python block directly below {MARKER}"
    return match[1]


def test_the_first_analysis_runs_on_the_demo_run(tmp_path: Path, capsys) -> None:
    """The block checks, then patches the run through ``cellpatcher.run_folder`` and reads its table."""
    (tmp_path / "experiment" / "ctrl" / "rep1").mkdir(parents=True)
    (tmp_path / "masks" / "cells" / "ctrl" / "rep1").mkdir(parents=True)
    shutil.copyfile(REAL_TIFF_IMAGE_PATH, tmp_path / "experiment" / "ctrl" / "rep1" / "demo.tif")
    shutil.copyfile(REAL_TIFF_LABELS_PATH, tmp_path / "masks" / "cells" / "ctrl" / "rep1" / "demo.tif")
    run = preprocess(tmp_path / "experiment", masks=tmp_path / "masks", output=tmp_path / "run")
    block = first_analysis()
    assert block.count(PLACEHOLDER) == 1, "the block's one placeholder is the run folder"
    work = tmp_path / "work"
    work.mkdir()
    script = work / "first_analysis.py"
    script.write_text(block.replace(PLACEHOLDER, repr(str(run))), encoding="utf-8")
    cwd = Path.cwd()
    os.chdir(work)
    try:
        found = runpy.run_path(str(script))
    finally:
        os.chdir(cwd)
    output = Path(found["result"].output)
    assert output == run.parent / f"{run.name}__cellpatcher"
    # Every default: cell mode; 2 of the demo's 10 objects do not touch the image border.
    patches = found["patches"]
    assert len(patches) == 2 and all(p.mode == "cell" and p.valid for p in patches)
    assert all((output / p.patch_file).is_file() for p in patches)
    assert capsys.readouterr().out.strip() == f"{output} 2"
