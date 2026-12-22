"""CellPatcher's settings: the defaults file, load, change, save; the one file every route runs.

The defaults file is the one source of the defaults: these tests hold it equal to the config
dataclasses (but for what is not a setting), and every other copy of a default (the percentile,
the scope words) equal to it.
"""

import json
import tomllib
from dataclasses import MISSING, asdict, fields
from importlib import resources

import numpy as np
import pytest
from morphobricks_normalization import scope_words
from morphobricks_normalization.settings import DEFAULT_PERCENTILE

import cellpatcher
from cellpatcher import CellPatcherConfig
from cellpatcher import settings as cp_settings
from cellpatcher.config import CommonConfig, NormalizationConfig
from cellpatcher.normalization import CSV_SCOPES
from cellpatcher.setting_checks import MODES, NORMALIZATION_SCOPES


def _declared():
    path = resources.files("cellpatcher") / "defaults.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _default(field):
    if field.default is not MISSING:
        return field.default
    return field.default_factory()


def _plain(value):
    return list(value) if isinstance(value, tuple) else value


def _settable(section, kind):
    """The fields of a config dataclass that are settings of ``section`` (:data:`NOT_SETTINGS` left out)."""
    return [field.name for field in fields(kind) if f"{section}.{field.name}" not in cp_settings.NOT_SETTINGS]


# One source: the defaults file equals the dataclasses -------------------------------------------


def test_the_defaults_file_has_the_mode_common_and_one_section_per_mode():
    data = _declared()
    assert data["settings_version"] == 1 and data["common"]["mode"]["default"] == CellPatcherConfig().mode
    assert set(data) - {"settings_version", "mode"} == {"common", "entry", *MODES}
    assert set(cp_settings.MODE_SECTIONS) == set(MODES)


def test_every_common_setting_is_a_commonconfig_field_with_its_default():
    common = _declared()["common"]
    skipped = (*cp_settings.SUB_TABLES, cp_settings.MODE, cp_settings.BORDER)
    flat = {key: entry for key, entry in common.items() if key not in skipped}
    assert common[cp_settings.MODE]["default"] == CellPatcherConfig().mode  # the mode is CellPatcherConfig's
    # the border setting is CellConfig.exclude_border written as its inverse, false: no border object kept
    assert common[cp_settings.BORDER]["default"] is (not CellPatcherConfig().cell.exclude_border)
    assert list(flat) == _settable("common", CommonConfig)
    for field in fields(CommonConfig):
        if field.name not in flat:
            continue
        entry = flat[field.name]
        if _default(field) is None:
            assert "default" not in entry, field.name  # off by default
        else:
            assert entry["default"] == _default(field), field.name


@pytest.mark.parametrize("name", list(cp_settings.SUB_TABLES))
def test_every_sub_table_default_is_its_dataclass_without_its_off_fields(name):
    kind = cp_settings.SUB_TABLES[name]
    declared = _declared()["common"][name]["default"]
    settable = _settable(f"common.{name}", kind)
    expected = {f.name: _plain(_default(f)) for f in fields(kind) if _default(f) is not None and f.name in settable}
    assert declared == expected
    # Off fields stay settable: every setting is named in the help.
    for field_name in settable:
        assert field_name in _declared()["common"][name]["help"], (name, field_name)


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_section_equals_its_dataclass(mode):
    kind = cp_settings.MODE_SECTIONS[mode]
    section = _declared()[mode]
    moved = ("exclude_border", "binary_mask_policy")  # in [common] and [entry] (Spec ADR 0013)
    names = [field.name for field in fields(kind) if mode != "cell" or field.name not in moved]
    if mode == "cell":
        names += list(cp_settings.CELL_ONLY)  # cell-only settings the config keeps in shared places
    assert list(section) == names
    for field in fields(kind):
        if field.name not in section:
            continue
        if _default(field) is None:
            assert "default" not in section[field.name], (mode, field.name)
        else:
            assert section[field.name]["default"] == _default(field), (mode, field.name)


def test_the_cell_only_settings_are_in_the_cell_section_with_the_configs_defaults():
    config = CellPatcherConfig()
    for name, (table, field_name) in cp_settings.CELL_ONLY.items():
        entry = _declared()["cell"][name]
        assert entry.get("default") == getattr(getattr(config, table), field_name), name
        assert name not in _declared()["common"][table]["default"]


def test_the_entry_settings_are_the_configs_choice_of_objects_off_by_default():
    config = CellPatcherConfig()
    assert list(_declared()["entry"]) == list(cp_settings.ENTRY_KEYS)
    for name, (table, field_name) in cp_settings.ENTRY_KEYS.items():
        assert "default" not in _declared()["entry"][name], name
        assert getattr(getattr(config, table), field_name) is None, name


@pytest.mark.parametrize(
    ("changes", "written"),
    [
        ({"common": {"object_set": "cells"}}, "write entry.object_set"),
        ({"common": {"matching": {"mask_id": "Cells"}}}, "write entry.mask_id"),
        ({"common": {"extraction": {"apply_mask": True}}}, "cell mode only: write cell.apply_mask"),
        ({"common": {"extraction": {"mask_fill_value": 1.0}}}, "cell mode only: write cell.mask_fill_value"),
    ],
)
def test_a_cell_only_setting_in_common_is_refused_naming_its_place(changes, written):
    with pytest.raises(cp_settings.SettingsError, match=written):
        cp_settings.load_settings(changes)


def test_the_cell_only_settings_reach_the_config_in_cell_mode_only():
    cell = {"apply_mask": True, "mask_fill_value": 2.0}
    entry = {"object_set": "cells", "mask_id": "Cells", "binary_mask_policy": "connected_components"}
    settings = cp_settings.load_settings({"cell": cell, "entry": entry})
    config = cp_settings.config_from_settings(settings, "cell")
    assert (config.common.object_set, config.matching.mask_id) == ("cells", "Cells")
    assert config.cell.binary_mask_policy == "connected_components"
    assert (config.extraction.apply_mask, config.extraction.mask_fill_value) == (True, 2.0)
    grid = cp_settings.config_from_settings(settings, "grid")  # kept in [cell] and [entry], not used by grid
    assert grid.common == CellPatcherConfig().common and grid.extraction == CellPatcherConfig().extraction
    assert grid.matching == CellPatcherConfig().matching
    again = cp_settings.settings_from_config(config)
    assert (again["cell"], again["entry"]) == (settings["cell"], settings["entry"])


def test_the_binary_mask_policy_applies_in_cell_mode_only():
    # Spec ADR 0013: [entry] is the cell mode's choice of objects; another mode keeps it unused, so an
    # in-memory grid run is not refused for a policy it never applies.
    settings = cp_settings.load_settings({"entry": {"binary_mask_policy": "connected_components"}})
    assert cp_settings.config_from_settings(settings, "cell").cell.binary_mask_policy == "connected_components"
    for mode in ("grid", "random", "whole_fov"):
        assert cp_settings.config_from_settings(settings, mode).cell.binary_mask_policy is None, mode
    image = np.zeros((16, 16), dtype=np.uint16)
    grid = cp_settings.update_settings(settings, {"common": {"mode": "grid"}, "grid": {"tile_size": 8}})
    result = cellpatcher.run_patching(image, settings=grid, image_metadata=[{"position_id": "fov1"}])
    assert len(result.patches) == 4


def test_the_border_setting_is_in_common_and_reaches_the_cell_config():
    settings = cp_settings.load_settings({"common": {"keep_border_objects": True}})
    assert cp_settings.config_from_settings(settings, "cell").cell.exclude_border is False
    assert cp_settings.config_from_settings(cp_settings.default_settings()).cell.exclude_border is True
    assert cp_settings.settings_from_config(cp_settings.config_from_settings(settings))["common"][
        "keep_border_objects"] is True


@pytest.mark.parametrize(("key", "section"), [
    ("keep_border_objects", "common"), ("object_set", "entry"), ("mask_id", "entry"), ("binary_mask_policy", "entry"),
])
def test_a_key_that_moved_out_of_cell_is_refused_naming_the_line_to_move(tmp_path, key, section):
    value = True if key == "keep_border_objects" else "cells"
    for given in ({"cell": {key: value}}, _written(tmp_path, f"[cell]\n{key} = {json.dumps(value)}\n")):
        with pytest.raises(cp_settings.MovedSettingsError) as caught:
            cp_settings.load_settings(given)
        assert f"cell.{key}: {key} is now in [{section}] ({section}.{key})" in str(caught.value)
        assert f"Move the line `{key} = {json.dumps(value)}` from [cell] to [{section}]" in str(caught.value)
        assert "`cellpatcher settings -o FILE` writes a new file to fill" in str(caught.value)
    with pytest.raises(cp_settings.MovedSettingsError):
        cp_settings.update_settings(cp_settings.default_settings(), {"cell": {key: value}})


def test_every_moved_key_of_a_file_is_named_once():
    with pytest.raises(cp_settings.MovedSettingsError) as caught:
        cp_settings.load_settings({"cell": {"keep_border_objects": True, "mask_id": "Cells", "min_area": 4}})
    assert [problem.key for problem in caught.value.problems] == ["cell.keep_border_objects", "cell.mask_id"]
    assert len(str(caught.value).splitlines()) == 2


def _written(tmp_path, text):
    path = tmp_path / "old.toml"
    path.write_text(f"settings_version = 1\n{text}", encoding="utf-8")
    return path


def test_common_with_the_mode_section_is_what_a_run_uses():
    for mode in MODES:
        parameters = cp_settings.request_parameters(cp_settings.default_settings(mode))
        others = {key for other in MODES if other != mode for key in _declared()[other]}
        assert not (set(parameters) & others - set(_declared()[mode])), mode


def test_every_setting_has_help_and_a_unit():
    for section, table in _declared().items():
        if section in ("settings_version", "mode"):
            continue
        for key, entry in table.items():
            assert entry["help"].strip(), (section, key)
            assert isinstance(entry["unit"], str), (section, key)


def test_the_default_settings_build_the_default_config():
    settings = cp_settings.default_settings()
    for mode in MODES:
        assert cp_settings.config_from_settings(settings, mode) == CellPatcherConfig(mode=mode)


# Copies of the normalization brick's defaults, held equal ---------------------------------------


def test_the_percentile_default_is_the_normalization_bricks():
    assert NormalizationConfig().percentile == DEFAULT_PERCENTILE
    assert tuple(_declared()["common"]["normalization"]["default"]["percentile"]) == DEFAULT_PERCENTILE


def test_the_scope_words_and_default_are_the_normalization_bricks():
    assert NORMALIZATION_SCOPES == scope_words.SCOPES
    assert NormalizationConfig().scope == scope_words.DEFAULT_SCOPE == "biological_repeat"
    assert set(CSV_SCOPES) == set(scope_words.SCOPES) - {"patch"}


def test_the_normalization_choices_are_the_normalization_bricks_own():
    # Issue #140: imported, not copied, so a choice normalization adds or removes is CellPatcher's too.
    from morphobricks_normalization import settings as brick

    from cellpatcher import setting_checks

    assert setting_checks.NORMALIZATION_SCOPES is scope_words.SCOPES
    assert setting_checks.NORMALIZATION_METHODS is brick.FLUORESCENCE_METHODS
    for name in ("IMAGE_TYPES", "RGB_METHODS", "POOLING_WEIGHTS", "PARTIAL_CHANNELS"):
        assert getattr(setting_checks, name) is getattr(brick, name), name


def test_image_is_read_as_fov_and_never_kept():
    with pytest.warns(DeprecationWarning, match="'image' is now called 'fov'"):
        config = NormalizationConfig(scope="image")
    assert config.scope == "fov"
    config = NormalizationConfig(scope="patch")
    config.scope = "image"  # assigned after construction: the run's check reads it as fov
    from cellpatcher.setting_checks import check_normalization_settings

    with pytest.warns(DeprecationWarning):
        check_normalization_settings(config)
    assert config.scope == "fov"


def test_an_unknown_scope_names_the_shared_words():
    with pytest.raises(ValueError, match="'biological_repeat'.*'fov'.*'plane'.*'patch'"):
        NormalizationConfig(scope="experiment")


# Load, modify, save, run ------------------------------------------------------------------------


def test_default_settings_hold_the_mode_and_every_section():
    settings = cp_settings.default_settings("grid")
    assert list(settings) == ["settings_version", "common", "entry", "cell", "grid", "random", "whole_fov"]
    assert settings["common"]["mode"] == "grid" and cp_settings.default_settings()["common"]["mode"] == "cell"
    with pytest.raises(ValueError, match="mode must be one of"):
        cp_settings.default_settings("tiles")


@pytest.mark.parametrize(("key", "change"), [
    ("common.output_dir", {"common": {"output_dir": "out"}}),
    ("common.condition", {"common": {"condition": "treated"}}),
    ("common.image_axes", {"common": {"image_axes": "CYX"}}),
    ("common.export.enabled", {"common": {"export": {"enabled": True}}}),
    ("common.normalization.plane_histograms", {"common": {"normalization": {"plane_histograms": "a.parquet"}}}),
    ("cell.exclude_border", {"cell": {"exclude_border": False}}),
])
def test_what_is_not_a_setting_is_refused_naming_why(key, change):
    with pytest.raises(cp_settings.SettingsError, match=f"not a setting: {key}: "):
        cp_settings.update_settings(cp_settings.default_settings(), change)
    with pytest.raises(cp_settings.SettingsError, match=f"not a setting: {key}: "):
        cp_settings.load_settings(change)


def test_the_settings_text_lists_every_setting_and_reads_back(tmp_path):
    settings = cp_settings.default_settings("random")
    text = cp_settings.settings_text(settings)
    assert 'mode = "random"' in text
    for section, table in _declared().items():
        if section in ("settings_version", "mode"):
            continue
        for key in table:
            assert f"\n{key} = " in text or f"\n# {key} = " in text, (section, key)
    assert "# max_area =   (off" in text  # an off setting: a comment, set by uncommenting it
    path = tmp_path / "s.toml"
    path.write_text(text, encoding="utf-8")
    assert cp_settings.load_settings(path) == settings
    assert cp_settings.load_settings(cp_settings.save_settings(settings, tmp_path / "saved.toml")) == settings


def test_a_settings_file_of_one_mode_section_without_the_mode_key_is_that_mode():
    assert cp_settings.load_settings({"settings_version": 1, "grid": {"tile_size": 64}})["common"]["mode"] == "grid"
    assert cp_settings.load_settings({"grid": {}, "cell": {}})["common"]["mode"] == "cell"
    assert cp_settings.load_settings({"grid": {}}, mode="random")["common"]["mode"] == "random"


def test_request_parameters_overlay_common_with_the_modes_section():
    settings = cp_settings.load_settings({"grid": {"tile_size": 64}})
    parameters = cp_settings.request_parameters(settings, "grid")
    assert parameters["tile_size"] == 64
    assert parameters["export"] == settings["common"]["export"]
    assert "n_patches" not in parameters  # another mode's section


@pytest.mark.parametrize("suffix", [".toml", ".json"])
def test_load_modify_save_load_gives_the_same_config(tmp_path, suffix):
    settings = cp_settings.load_settings(
        {"entry": {"object_set": "cells"}, "common": {"normalization": {"enabled": True, "scope": "fov"}}}, mode="cell"
    )
    settings = cp_settings.update_settings(
        settings,
        {
            "random": {"n_patches": 7, "min_mask_fraction": 0.5},
            "common": {"normalization": {"clip": [0.0, 1.0]}, "matching": {"mask_type": "cells"}},
        },
    )
    path = cp_settings.save_settings(settings, tmp_path / f"cellpatcher{suffix}")
    again = cp_settings.load_settings(path)
    config = cp_settings.config_from_settings(again, "random")
    assert config == cp_settings.config_from_settings(settings, "random")
    assert config.random.n_patches == 7 and config.random.min_mask_fraction == 0.5
    assert config.matching.mask_type == "cells"
    assert config.normalization.clip == (0.0, 1.0)
    assert config.common.object_set is None  # a cell-only setting: not used in random mode
    assert cp_settings.config_from_settings(again, "cell").common.object_set == "cells"
    assert cp_settings.request_parameters(again, "random") == cp_settings.request_parameters(settings, "random")


def test_a_settings_file_may_set_a_sub_table_as_a_toml_table(tmp_path):
    path = tmp_path / "cellpatcher.toml"
    path.write_text(
        'settings_version = 1\n\n[common.normalization]\nenabled = true\nscope = "patch"\n\n'
        "[cell]\nmin_area = 20\n",
        encoding="utf-8",
    )
    settings = cp_settings.load_settings(path, mode="cell")
    config = cp_settings.config_from_settings(settings, "cell")
    assert config.normalization.enabled and config.normalization.scope == "patch"
    assert config.normalization.method == "percentile"  # merged key by key onto the defaults
    assert config.export.enabled is False  # the other enabled stays apart
    assert config.cell.min_area == 20


def test_update_settings_leaves_its_input_and_turns_an_off_setting_off_again():
    settings = cp_settings.load_settings({"common": {"matching": {"mask_type": "cells"}}})
    changed = cp_settings.update_settings(settings, {"common": {"matching": {"mask_type": None}}})
    assert settings["common"]["matching"]["mask_type"] == "cells"
    assert "mask_type" not in changed["common"]["matching"]
    changed = cp_settings.update_settings(changed, {"cell": {"max_area": 10}})
    changed = cp_settings.update_settings(changed, {"cell": {"max_area": None}})
    assert "max_area" not in changed["cell"]


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"tiles": {"size": 1}}, "unknown section"),
        ({"grid": {"size": 1}}, r"grid\.size is not a setting"),
        ({"common": {"normalization": {"scale": 1}}}, r"common\.normalization\.scale is not a known key"),
        ({"common": {"filters": {"threshold": 1}}}, r"common\.filters\.threshold is not a known key"),
        ({"settings_version": 2}, "settings_version 2"),
    ],
)
def test_an_unknown_section_key_or_version_is_refused_naming_it(changes, match):
    with pytest.raises(cp_settings.SettingsError, match=match):
        cp_settings.load_settings(changes)
    with pytest.raises(cp_settings.SettingsError, match=match):
        cp_settings.update_settings(cp_settings.default_settings(), changes)


def test_every_value_is_checked_by_the_config():
    with pytest.raises(ValueError, match="tile_size"):
        cp_settings.load_settings({"grid": {"tile_size": 0}})
    with pytest.raises(ValueError, match="Scope 'experiment' does not exist"):
        cp_settings.update_settings(
            cp_settings.default_settings(), {"common": {"normalization": {"scope": "experiment"}}}
        )


def test_the_old_scope_word_is_read_and_written_as_fov(tmp_path):
    with pytest.warns(DeprecationWarning, match="'image' is now called 'fov'"):
        settings = cp_settings.load_settings({"common": {"normalization": {"scope": "image"}}})
    assert settings["common"]["normalization"]["scope"] == "fov"
    path = cp_settings.save_settings(settings, tmp_path / "s.toml")
    assert '"image"' not in path.read_text(encoding="utf-8")


def test_an_explicit_none_that_is_not_a_default_is_refused_in_toml_and_kept_in_json(tmp_path):
    settings = cp_settings.load_settings({"random": {"seed": None}})
    with pytest.raises(cp_settings.SettingsError, match="random.seed is None"):
        cp_settings.save_settings(settings, tmp_path / "s.toml")
    path = cp_settings.save_settings(settings, tmp_path / "s.json")
    assert cp_settings.config_from_settings(cp_settings.load_settings(path), "random").random.seed is None


def test_settings_from_config_is_the_inverse_of_config_from_settings():
    config = CellPatcherConfig(mode="grid")
    config.grid.tile_size = 32
    config.normalization.enabled = True
    config.normalization.scope = "patch"
    config.extraction.output_size = (16, 24)
    settings = cp_settings.settings_from_config(config)
    again = cp_settings.config_from_settings(settings)
    config.extraction.output_size = [16, 24]  # as a settings file reads it back
    assert again == config
    assert cp_settings.settings_from_config(again) == settings


# Old files stay readable forever ----------------------------------------------------------------


def _old_config(mode="grid", **sections):
    data = {"run_config_version": 2, "mode": mode, **asdict(CellPatcherConfig(mode=mode))}
    for name, values in sections.items():
        data[name].update(values)
    return data


def test_a_config_json_written_before_v0_10_is_read_as_settings(tmp_path):
    data = _old_config(grid={"tile_size": 64}, normalization={"enabled": True, "scope": "image"})
    path = tmp_path / "grid_config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.warns(DeprecationWarning, match="'image' is now called 'fov'"):
        settings = cp_settings.load_settings(path)
    config = cp_settings.config_from_settings(settings, "grid")
    assert config.grid.tile_size == 64
    assert config.normalization.enabled and config.normalization.scope == "fov"
    assert settings["common"]["mode"] == "grid" and "run_config_version" not in settings


def test_a_run_config_json_record_is_read_as_settings_ignoring_its_records(tmp_path):
    data = _old_config(mode="cell", common={"preprocessing_run": "run"})
    data.update(
        preprocessing={"run": "run", "manifest_sha256": "0" * 64, "layout": {"image": "YX", "mask": "YX"}},
        mask_conversions=[],
        normalization_settings={"scope": "fov"},
    )
    for name in ("image_axes", "mask_axes", "condition", "biological_repeat", "technical_repeat"):
        data["common"].pop(name)
    data["cell"]["exclude_border"] = False
    settings = cp_settings.load_settings(data)
    assert settings["common"]["mode"] == "cell" and settings["common"]["keep_border_objects"] is True
    assert "preprocessing_run" not in settings["common"]  # a run record, not a setting: left out
    assert cp_settings.config_from_settings(settings).cell.exclude_border is False


def test_an_old_config_of_another_version_is_refused():
    with pytest.raises(ValueError, match="run_config_version 1"):
        cp_settings.load_settings({"run_config_version": 1, "mode": "cell"})


# The removed config functions ------------------------------------------------------------------


@pytest.mark.parametrize("name", [
    "load_config", "save_default_config", "save_config_for_mode", "apply_overrides", "default_config",
    "patch_run", "patch_run",
])
def test_the_config_functions_are_removed_for_the_settings(name):
    assert not hasattr(cellpatcher, name) and name not in cellpatcher.__all__


def test_a_config_json_written_before_v0_10_is_still_read_with_its_mode(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps(_old_config(mode="whole_fov", whole_fov={"square_cover": True})), encoding="utf-8")
    config = cp_settings.config_from_settings(cp_settings.load_settings(path))
    assert config.mode == "whole_fov" and config.whole_fov.square_cover is True


def test_a_mode_section_the_settings_lack_is_at_its_defaults(tmp_path):
    settings = cp_settings.load_settings({"common": {"z_policy": "first"}}, mode="grid")
    assert cp_settings.config_from_settings(settings, "cell").cell == CellPatcherConfig().cell
    path = cp_settings.save_settings({"common": {"z_policy": "first"}}, tmp_path / "common_only.toml")
    assert cp_settings.config_from_settings(cp_settings.load_settings(path), "random").common.z_policy == "first"

