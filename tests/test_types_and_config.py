import json

import pytest

from cellpatcher.config import CellConfig, CellPatcherConfig, GridConfig, MatchConfig, RandomConfig
from cellpatcher import settings as cp_settings
from tests.helpers import load_run_config
from cellpatcher.pipeline import run_patching
from cellpatcher.types import PatchRegion


def test_patch_region_height_width():
    region = PatchRegion(patch_id="p1", y0=2, y1=10, x0=3, x1=11)
    assert region.height == 8
    assert region.width == 8


def test_patch_region_has_z_false_for_2d():
    region = PatchRegion(patch_id="p1", y0=0, y1=2, x0=0, x1=3)
    assert region.has_z is False


def test_patch_region_has_z_true_for_3d():
    region = PatchRegion(patch_id="p1", y0=0, y1=2, x0=0, x1=3, z0=1, z1=5)
    assert region.has_z is True


def test_patch_region_rejects_invalid_y_coordinates():
    with pytest.raises(ValueError):
        PatchRegion(patch_id="p1", y0=5, y1=5, x0=0, x1=1)


def test_patch_region_rejects_invalid_x_coordinates():
    with pytest.raises(ValueError):
        PatchRegion(patch_id="p1", y0=0, y1=1, x0=2, x1=2)


def test_patch_region_validates_z_pairing():
    with pytest.raises(ValueError):
        PatchRegion(patch_id="p1", y0=0, y1=2, x0=0, x1=2, z0=1)


def test_patch_region_to_dict_contains_expected_keys():
    region = PatchRegion(patch_id="p1", y0=0, y1=2, x0=0, x1=2)
    payload = region.to_dict()
    assert {"patch_id", "y0", "y1", "x0", "x1", "has_z"}.issuperset({"patch_id", "y0", "x1"})
    assert "patch_id" in payload
    assert "y0" in payload
    assert "x1" in payload


@pytest.mark.parametrize("mode", ["cell", "random", "whole_fov", "grid"])
def test_cell_patcher_config_accepts_modes(mode):
    cfg = CellPatcherConfig(mode=mode)
    assert cfg.mode == mode


def test_cell_patcher_config_rejects_invalid_mode():
    with pytest.raises(ValueError):
        CellPatcherConfig(mode="bad")


def test_cell_config_rejects_invalid_center_on():
    with pytest.raises(ValueError):
        CellConfig(center_on="middle")


def test_cell_config_rejects_invalid_binary_mask_policy():
    with pytest.raises(ValueError):
        CellConfig(binary_mask_policy="invalid")


def test_random_config_rejects_invalid_n_patches():
    with pytest.raises(ValueError):
        RandomConfig(n_patches=0)


def test_grid_config_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        GridConfig(overlap=1.0)


def test_match_config_holds_the_mask_type_and_mask_id_only():
    # Issue #45: the pairing is the preprocessing brick's; only the mask type is chosen, and (CP-2)
    # the cell-mode object set by its description mask ID.
    from dataclasses import asdict

    assert asdict(MatchConfig(mask_type="cells")) == {"mask_type": "cells", "mask_id": None}
    with pytest.raises(ValueError, match="mask_type"):
        MatchConfig(mask_type="")
    with pytest.raises(ValueError, match="matching.mask_id must be None or a non-empty name"):
        MatchConfig(mask_id=" ")
    config = MatchConfig()
    with pytest.raises(AttributeError):
        config.strategy = "exact_or_suffix"  # Q-CP-c: slots=True, never silently set
    for name, value in (("strategy", "exact_or_suffix"), ("mask_suffixes", ("_mask",)), ("case_sensitive", False),
                        ("ignore_unrequested_masks", False), ("strategy", None)):
        with pytest.raises(TypeError, match=name):
            MatchConfig(**{name: value})


@pytest.mark.parametrize("section", ["common", "cell", "random", "grid", "whole_fov", "filters", "export",
                                     "extraction", "matching", "normalization"])
def test_an_unknown_config_attribute_is_refused(section):
    # Q-CP-c (compatibility sweep): every config dataclass has slots, so a typo is an AttributeError,
    # never an attribute nobody reads.
    config = CellPatcherConfig()
    with pytest.raises(AttributeError):
        getattr(config, section).no_such_setting = 1
    with pytest.raises(AttributeError):
        config.no_such_section = 1


def test_an_old_run_config_with_the_former_matching_fails_clearly(tmp_path):
    old = {
        "run_config_version": 2,
        "mode": "cell",
        "matching": {
            "strategy": "exact_or_suffix",
            "mask_suffixes": ["_mask", "_labels", "_label", "_seg", "_segmentation"],
            "case_sensitive": False,
            "ignore_unrequested_masks": False,
        },
    }
    (tmp_path / "run_config.json").write_text(json.dumps(old))
    # Removed in v0.1.1; since the compatibility sweep (CP-7) unknown keys of the section.
    with pytest.raises(TypeError, match="strategy"):
        load_run_config(tmp_path / "run_config.json")
    old["matching"] = {"mask_type": "cells"}
    (tmp_path / "run_config.json").write_text(json.dumps(old))
    assert load_run_config(tmp_path / "run_config.json").matching == MatchConfig(mask_type="cells")


def test_run_patching_cell_mode_requires_images_and_masks():
    with pytest.raises(ValueError):
        run_patching(config=CellPatcherConfig(mode="cell"))


# ---------------------------------------------------------------------------
# CellConfig additional validation
# ---------------------------------------------------------------------------

def test_cell_config_rejects_min_area_below_one():
    with pytest.raises(ValueError, match="min_area"):
        CellConfig(min_area=0)


def test_cell_config_rejects_max_area_below_min_area():
    with pytest.raises(ValueError, match="max_area"):
        CellConfig(min_area=5, max_area=3)


# ---------------------------------------------------------------------------
# RandomConfig validation
# ---------------------------------------------------------------------------

def test_random_config_rejects_non_positive_patch_size():
    with pytest.raises(ValueError, match="patch_size"):
        RandomConfig(patch_size=0)


# ---------------------------------------------------------------------------
# GridConfig validation
# ---------------------------------------------------------------------------

def test_grid_config_rejects_non_positive_tile_size():
    with pytest.raises(ValueError, match="tile_size"):
        GridConfig(tile_size=0)


# ---------------------------------------------------------------------------
# FilterConfig additional validation
# ---------------------------------------------------------------------------

from cellpatcher.config import FilterConfig


def test_filter_config_rejects_negative_min_foreground_fraction():
    with pytest.raises(ValueError, match="min_foreground_fraction"):
        FilterConfig(min_foreground_fraction=-0.1)


def test_filter_config_rejects_fraction_above_one():
    with pytest.raises(ValueError, match="min_foreground_fraction"):
        FilterConfig(min_foreground_fraction=1.1)


def test_filter_config_rejects_non_numeric_min_mean_intensity():
    with pytest.raises(ValueError, match="min_mean_intensity"):
        FilterConfig(min_mean_intensity="high")


def test_filter_config_rejects_non_valid_foreground_threshold_type():
    with pytest.raises(ValueError, match="foreground_threshold"):
        FilterConfig(foreground_threshold=[0.5])


# ---------------------------------------------------------------------------
# ExportConfig validation
# ---------------------------------------------------------------------------

from cellpatcher.config import ExportConfig


def test_export_config_rejects_non_bool_enabled():
    with pytest.raises(ValueError, match="enabled"):
        ExportConfig(enabled="yes")


def test_export_config_rejects_non_bool_save_metadata_csv():
    with pytest.raises(ValueError, match="save_metadata_csv"):
        ExportConfig(save_metadata_csv=1)


def test_export_config_rejects_invalid_image_format():
    with pytest.raises(ValueError, match="image_format"):
        ExportConfig(image_format="png")


# ---------------------------------------------------------------------------
# ExtractionConfig validation
# ---------------------------------------------------------------------------

from cellpatcher.config import ExtractionConfig
from tests.helpers import named


def test_extraction_config_rejects_invalid_pad_mode():
    with pytest.raises(ValueError, match="pad_mode"):
        ExtractionConfig(pad_mode="reflect")


def test_extraction_config_rejects_zero_output_size_int():
    with pytest.raises(ValueError, match="output_size"):
        ExtractionConfig(output_size=0)


def test_extraction_config_rejects_zero_output_size_tuple():
    with pytest.raises(ValueError, match="output_size"):
        ExtractionConfig(output_size=(0, 4))


def test_extraction_config_rejects_wrong_output_size_type():
    with pytest.raises(ValueError, match="output_size"):
        ExtractionConfig(output_size="large")


def test_extraction_config_rejects_negative_resize_order():
    with pytest.raises(ValueError, match="resize_order"):
        ExtractionConfig(resize_order=-1)


def test_extraction_config_rejects_non_bool_apply_mask():
    with pytest.raises(ValueError, match="apply_mask"):
        ExtractionConfig(apply_mask="yes")


def test_extraction_config_rejects_non_numeric_mask_fill_value():
    with pytest.raises(ValueError, match="mask_fill_value"):
        ExtractionConfig(mask_fill_value="zero")


# ---------------------------------------------------------------------------
# run_patching entry-point validation
# ---------------------------------------------------------------------------

def test_run_patching_with_none_config_uses_cell_mode_default():
    """run_patching(config=None) should default to CellPatcherConfig() which is mode='cell'."""
    import numpy as np
    img = np.zeros((6, 6))
    mask = np.zeros((6, 6), dtype=int)
    mask[2:4, 2:4] = 1
    result = run_patching(images=img, masks=mask, config=None, image_metadata=named(img))
    assert len(result.patches) == 1


def test_run_patching_rejects_non_config_instance():
    import numpy as np
    with pytest.raises(TypeError, match="CellPatcherConfig"):
        run_patching(images=np.zeros((4, 4)), config={"mode": "grid"}, image_metadata=named(np.zeros((4, 4))))


# ---------------------------------------------------------------------------
# The settings file: every route's settings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["cell", "random", "grid", "whole_fov"])
def test_the_settings_file_holds_the_mode_common_and_every_mode_section(tmp_path, mode):
    out = cp_settings.save_settings(cp_settings.default_settings(mode), tmp_path / f"{mode}.json")
    data = json.loads(out.read_text())
    assert list(data) == ["settings_version", "common", "entry", "cell", "grid", "random", "whole_fov"]
    assert data["common"]["mode"] == mode
    for sub_table in ("filters", "export", "extraction", "matching", "normalization"):
        assert sub_table in data["common"]


def test_an_unknown_mode_is_refused(tmp_path):
    with pytest.raises(ValueError, match="mode must be one of"):
        cp_settings.default_settings("bad_mode")
    with pytest.raises(ValueError, match="mode must be one of"):
        cp_settings.update_settings(cp_settings.default_settings(), {"common": {"mode": "bad_mode"}})


def test_changes_leave_the_settings_given_unchanged():
    settings = cp_settings.default_settings()
    changed = cp_settings.update_settings(settings, {"common": {"mode": "grid"}, "grid": {"tile_size": 64}})
    assert (changed["common"]["mode"], changed["grid"]["tile_size"]) == ("grid", 64)
    assert (settings["common"]["mode"], settings["grid"]["tile_size"]) == ("cell", 128)


def test_the_settings_config_has_the_dataclass_defaults(tmp_path):
    out = cp_settings.save_settings(cp_settings.default_settings("grid"), tmp_path / "cfg.json")
    assert cp_settings.config_from_settings(cp_settings.load_settings(out)) == CellPatcherConfig(mode="grid")


@pytest.mark.parametrize(("change", "word"), [
    ({"nonexistent": {"x": 1}}, "nonexistent"),
    ({"grid": {"nonexistent": 1}}, "nonexistent"),
    ({"common": {"image_axes": "CYX"}}, "not a setting"),
])
def test_unknown_keys_and_keys_that_are_not_settings_are_refused(change, word):
    with pytest.raises(ValueError, match=word):
        cp_settings.update_settings(cp_settings.default_settings(), change)


def test_the_mask_source_settings_are_removed(tmp_path):
    # Removed in v0.2.0 (CP-2b); since the compatibility sweep (CP-9) unknown keys, at their old
    # defaults too: only version-2 files are read, and version 2 never wrote them.
    from cellpatcher.config import CommonConfig

    with pytest.raises(TypeError, match="mask_source"):
        CommonConfig(mask_source="ngff_labels")
    path = tmp_path / "run_config.json"
    for common in ({"mask_source": "tiff_tree", "mask_label_name": None}, {"mask_label_name": "cells"}):
        path.write_text(json.dumps({"run_config_version": 2, "mode": "grid", "common": common}))
        with pytest.raises(TypeError, match="mask_"):
            load_run_config(path)


def test_settings_files_and_old_config_files(tmp_path):
    # CP-8 (compatibility sweep, A15): a config JSON is read at version 2 only.
    path = cp_settings.save_settings(cp_settings.default_settings("grid"), tmp_path / "g.json")
    data = json.loads(path.read_text())
    assert data["settings_version"] == 1 and "run_config_version" not in data
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"mode": "grid", "grid": {"tile_size": 64}, "filters": {}}))
    with pytest.raises(ValueError, match=r"has no run_config_version.*version 2 only"):
        cp_settings.load_settings(path)
    path.write_text(json.dumps({"run_config_version": 1, "mode": "grid"}))
    with pytest.raises(ValueError, match="run_config_version 1; this CellPatcher reads version 2 only"):
        load_run_config(path)
    path.write_text(json.dumps({"common": {"mode": "grid"}, "grid": {"tile_size": 64}}))  # settings that set only these
    assert cp_settings.load_settings(path)["grid"]["tile_size"] == 64
