"""Issue #145 (consolidation item A9): a described run's object set is its canonical mask ID.

The resolver binds the description's mask ID; that ID, never the mask's source type (a folder
label) made into a name, and never a default, is the ``object_set`` of the run's cell-mode patches.
"""

import importlib.util

import numpy as np
import pytest

from cellpatcher.config import CellPatcherConfig
from cellpatcher.io import write_array
from cellpatcher.orchestration import run_patching_pipeline
from tests.helpers import TEST_IDS, preprocess

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("morphobricks_preprocessing") is None, reason="needs morphobricks-preprocessing"
)


def _image():
    return np.random.default_rng(0).integers(0, 1000, (32, 32), dtype=np.uint16)


def _labels():
    """Two square objects, labels 3 and 40."""
    labels = np.zeros((32, 32), dtype=np.uint16)
    labels[4:10, 4:10] = 3
    labels[18:24, 16:22] = 40
    return labels


def _cell_config():
    config = CellPatcherConfig(mode="cell")
    config.cell.patch_size, config.cell.exclude_border = 8, False
    return config


def _typed_masks(tmp_path, types):
    """One image and, for each mask type, a mask holding the same labels (``<type>/img.tif``)."""
    images, masks = tmp_path / "images", tmp_path / "masks"
    write_array(images / "img.tif", _image(), axes="YX")
    for mask_type in types:
        write_array(masks / mask_type / "img.tif", _labels(), axes="YX")
    return images, masks


def _by_mask_id(images, masks, mask_ids, mask_id):
    """The cell-mode patches of the mask *mask_id*, the description declaring *mask_ids* by source type."""
    config = _cell_config()
    config.matching.mask_type, config.matching.mask_id = None, mask_id
    config.common.preprocessing_run = str(preprocess(images, masks=masks, ids={**TEST_IDS, **mask_ids}))
    return run_patching_pipeline(images, mask_folder_path=masks, config=config).patches


def test_the_object_set_is_the_mask_id_not_its_source_type(tmp_path):
    images, masks = _typed_masks(tmp_path, ["cell masks"])
    patches = _by_mask_id(images, masks, {"cell masks": "Cells"}, "Cells")
    assert patches and {patch.object_set for patch in patches} == {"Cells"}  # was "cell_masks"
    fov = "single/single/single/img"
    assert {patch.patch_id for patch in patches} == {f"{fov}/Cells/label3", f"{fov}/Cells/label40"}


def test_source_types_that_sanitise_alike_keep_their_own_mask_ids(tmp_path):
    # "cell masks" and "cell_masks" both became the object set "cell_masks": the same label in the
    # two masks gave one patch_id. Each mask is now its own object set, and the same labels differ.
    images, masks = _typed_masks(tmp_path, ["cell masks", "cell_masks"])
    mask_ids = {"cell masks": "Cells", "cell_masks": "Nuclei"}
    cells = _by_mask_id(images, masks, mask_ids, "Cells")
    nuclei = _by_mask_id(images, masks, mask_ids, "Nuclei")
    assert {p.label_id for p in cells} == {p.label_id for p in nuclei} == {3, 40}  # the same labels
    assert {p.object_set for p in cells} == {"Cells"} and {p.object_set for p in nuclei} == {"Nuclei"}
    assert not {p.patch_id for p in cells} & {p.patch_id for p in nuclei}
    for patch in cells + nuclei:  # the full FOV key is kept
        assert (patch.condition, patch.biological_repeat, patch.technical_repeat, patch.position_id) == (
            "single", "single", "single", "img"
        )


def test_an_explicit_object_set_still_names_a_described_run(tmp_path):
    images, masks = _typed_masks(tmp_path, ["cell masks"])
    config = _cell_config()
    config.matching.mask_type, config.matching.mask_id = None, "Cells"
    config.common.object_set = "cytoplasm"
    config.common.preprocessing_run = str(preprocess(images, masks=masks, ids={**TEST_IDS, "cell masks": "Cells"}))
    patches = run_patching_pipeline(images, mask_folder_path=masks, config=config).patches
    assert {patch.object_set for patch in patches} == {"cytoplasm"}


def test_a_run_that_bound_no_mask_id_is_refused_not_named_mask():
    from cellpatcher import file_runs

    with pytest.raises(ValueError, match="bound no mask ID"):
        file_runs._described_object_set(None)
