"""``run_config.json`` names the CellPatcher that wrote it (issue #148), and files without that still open."""

import json
from importlib import metadata

import numpy as np
from morphobricks_preprocessing.code_identity import code_identity
from morphobricks_preprocessing.lineage_schema import IDENTITY_KEYS

from cellpatcher import read_patch_table, run_patching
from cellpatcher.config import CellPatcherConfig, config_from_dict
from cellpatcher.orchestration import patch_run
from cellpatcher.settings import load_settings
from tests.helpers import cell_folders, file_run_config, named


def _in_memory(out):
    config = CellPatcherConfig(mode="grid")
    config.grid.tile_size, config.common.output_dir, config.export.enabled = 8, str(out), True
    image = np.arange(256, dtype=np.uint16).reshape(16, 16)
    run_patching(images=image, config=config, image_metadata=named(image))
    return out / "run_config.json"


def _file_run(tmp_path, out):
    images, masks = cell_folders(tmp_path)
    config = file_run_config(CellPatcherConfig(mode="cell"), images, masks=masks)
    config.common.output_dir, config.export.enabled = str(out), True
    patch_run(images, config=config, masks_root=masks)
    return out / "run_config.json"


def test_both_routes_record_cellpatchers_own_identity_in_preprocessings_form(tmp_path):
    for path in (_in_memory(tmp_path / "memory"), _file_run(tmp_path, tmp_path / "files")):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["run_config_version"] == 2
        assert data["code"] == {"cellpatcher": code_identity("cellpatcher")}
        assert tuple(data["code"]["cellpatcher"]) == IDENTITY_KEYS
        assert data["code"]["cellpatcher"]["version"] == metadata.version("cellpatcher")


def test_every_reader_gives_the_same_with_and_without_the_identity(tmp_path):
    path = _file_run(tmp_path, tmp_path / "files")
    new = json.loads(path.read_text(encoding="utf-8"))
    patches, table_config = read_patch_table(path.parent / "patches.csv")
    settings = load_settings(path)
    old = {key: value for key, value in new.items() if key != "code"}  # the file as written before #148
    assert old != new
    path.write_text(json.dumps(old), encoding="utf-8")
    assert config_from_dict(old) == config_from_dict(new)
    assert load_settings(path) == settings
    old_patches, old_table_config = read_patch_table(path.parent / "patches.csv")
    assert old_patches == patches and old_table_config == old and table_config == new


def test_code_that_was_never_installed_is_recorded_as_such_and_does_not_stop_the_run(tmp_path, monkeypatch):
    from morphobricks_preprocessing import code_identity as module

    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(module, "code_identity", missing)
    data = json.loads(_in_memory(tmp_path / "memory").read_text(encoding="utf-8"))
    assert data["code"]["cellpatcher"] == {
        "distribution": "cellpatcher", "version": None, "verified": False, "record_sha256": None,
        "vcs_commit": None, "reason": "not installed",
    }
    assert config_from_dict(data).mode == "grid"
