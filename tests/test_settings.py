"""CellPatcher's settings (MorphoBricks-Spec ADR 0011): defaults file, load, modify, save, run.

The defaults file is the one source of the defaults: these tests hold it equal to the config
dataclasses, and every other copy of a default (the percentile, the scope words) equal to it.
"""

import json
import tomllib
import warnings
from dataclasses import MISSING, asdict, fields
from importlib import resources

import pytest
from morphobricks_normalization import scope_words
from morphobricks_normalization.settings import DEFAULT_PERCENTILE

from cellpatcher import (
    CellPatcherConfig,
    apply_overrides,
    load_config,
    save_config_for_mode,
    save_default_config,
)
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


# One source: the defaults file equals the dataclasses -------------------------------------------


def test_the_defaults_file_has_common_and_one_section_per_mode():
    data = _declared()
    assert data["settings_version"] == 1
    assert set(data) - {"settings_version"} == {"common", *MODES}
    assert set(cp_settings.MODE_SECTIONS) == set(MODES)


def test_every_common_setting_is_a_commonconfig_field_with_its_default():
    common = _declared()["common"]
    flat = {key: entry for key, entry in common.items() if key not in cp_settings.SUB_TABLES}
    assert list(flat) == [field.name for field in fields(CommonConfig)]
    for field in fields(CommonConfig):
        entry = flat[field.name]
        if _default(field) is None:
            assert "default" not in entry, field.name  # off by default
        else:
            assert entry["default"] == _default(field), field.name


@pytest.mark.parametrize("name", list(cp_settings.SUB_TABLES))
def test_every_sub_table_default_is_its_dataclass_without_its_off_fields(name):
    kind = cp_settings.SUB_TABLES[name]
    declared = _declared()["common"][name]["default"]
    expected = {field.name: _plain(_default(field)) for field in fields(kind) if _default(field) is not None}
    assert declared == expected
    # Off fields stay settable: every field is named in the help.
    for field in fields(kind):
        assert field.name in _declared()["common"][name]["help"], (name, field.name)


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_section_equals_its_dataclass(mode):
    kind = cp_settings.MODE_SECTIONS[mode]
    section = _declared()[mode]
    assert list(section) == [field.name for field in fields(kind)]
    for field in fields(kind):
        if _default(field) is None:
            assert "default" not in section[field.name], (mode, field.name)
        else:
            assert section[field.name]["default"] == _default(field), (mode, field.name)


def test_every_setting_has_help_and_a_unit():
    for section, table in _declared().items():
        if section == "settings_version":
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


def test_default_settings_of_a_mode_hold_common_and_that_mode():
    settings = cp_settings.default_settings("grid")
    assert list(settings) == ["settings_version", "common", "grid"]
    assert "mode" not in settings["common"]  # the selector, never a key
    with pytest.raises(ValueError, match="mode must be one of"):
        cp_settings.default_settings("tiles")


def test_request_parameters_overlay_common_with_the_modes_section():
    settings = cp_settings.load_settings({"grid": {"tile_size": 64}})
    parameters = cp_settings.request_parameters(settings, "grid")
    assert parameters["tile_size"] == 64
    assert parameters["export"] == settings["common"]["export"]
    assert "n_patches" not in parameters  # another mode's section


@pytest.mark.parametrize("suffix", [".toml", ".json"])
def test_load_modify_save_load_gives_the_same_config(tmp_path, suffix):
    settings = cp_settings.load_settings(
        {"common": {"output_dir": "out", "normalization": {"enabled": True, "scope": "fov"}}}, mode="random"
    )
    settings = cp_settings.update_settings(
        settings,
        {
            "random": {"n_patches": 7, "min_mask_fraction": 0.5},
            "common": {"normalization": {"plane_histograms": "run/plane_histograms.parquet", "clip": [0.0, 1.0]}},
        },
    )
    path = cp_settings.save_settings(settings, tmp_path / f"cellpatcher{suffix}")
    again = cp_settings.load_settings(path)
    config = cp_settings.config_from_settings(again, "random")
    assert config == cp_settings.config_from_settings(settings, "random")
    assert config.random.n_patches == 7 and config.random.min_mask_fraction == 0.5
    assert config.normalization.plane_histograms == "run/plane_histograms.parquet"
    assert config.normalization.clip == (0.0, 1.0)
    assert config.common.output_dir == "out"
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
    settings = cp_settings.load_settings({"common": {"normalization": {"plane_histograms": "a.csv"}}})
    changed = cp_settings.update_settings(settings, {"common": {"normalization": {"plane_histograms": None}}})
    assert settings["common"]["normalization"]["plane_histograms"] == "a.csv"
    assert "plane_histograms" not in changed["common"]["normalization"]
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
    assert cp_settings.config_from_settings(settings, "grid") == config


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
    assert "mode" not in settings and "run_config_version" not in settings


def test_a_run_config_json_record_is_read_as_settings_ignoring_its_records(tmp_path):
    data = _old_config(mode="cell", common={"preprocessing_run": "run"})
    data.update(
        preprocessing={"run": "run", "manifest_sha256": "0" * 64, "layout": {"image": "YX", "mask": "YX"}},
        mask_conversions=[],
        normalization_settings={"scope": "fov"},
    )
    for name in ("image_axes", "mask_axes", "condition", "biological_repeat", "technical_repeat"):
        data["common"].pop(name)
    settings = cp_settings.load_settings(data)
    assert cp_settings.config_from_settings(settings, "cell").common.preprocessing_run == "run"


def test_an_old_config_of_another_version_is_refused():
    with pytest.raises(ValueError, match="run_config_version 1"):
        cp_settings.load_settings({"run_config_version": 1, "mode": "cell"})


# The deprecated wrappers ------------------------------------------------------------------------


def test_the_deprecated_wrappers_warn_naming_the_release_that_removes_them(tmp_path):
    with pytest.warns(DeprecationWarning, match="removed in CellPatcher v0.11.0"):
        save_default_config(tmp_path / "all.json")
    with pytest.warns(DeprecationWarning, match="removed in CellPatcher v0.11.0"):
        save_config_for_mode("grid", tmp_path / "grid.toml")
    with pytest.warns(DeprecationWarning, match="removed in CellPatcher v0.11.0"):
        config = load_config(tmp_path / "grid.toml")
    assert config == CellPatcherConfig(mode="grid")
    with pytest.warns(DeprecationWarning, match="removed in CellPatcher v0.11.0"):
        assert apply_overrides(config, {"grid.tile_size": 8}).grid.tile_size == 8


def test_the_deprecated_writers_write_settings_files(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        path = save_default_config(tmp_path / "nested" / "all.json")
        assert load_config(path) == CellPatcherConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["settings_version"] == 1 and "run_config_version" not in data
    assert cp_settings.load_settings(path) == cp_settings.default_settings()


def test_load_config_still_reads_a_config_json_written_before_v0_10(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps(_old_config(mode="whole_fov", whole_fov={"square_cover": True})), encoding="utf-8")
    with pytest.warns(DeprecationWarning, match="load_config"):
        config = load_config(path)
    assert config.mode == "whole_fov" and config.whole_fov.square_cover is True


def test_a_mode_section_the_settings_lack_is_at_its_defaults(tmp_path):
    settings = cp_settings.load_settings({"common": {"output_dir": "out"}}, mode="grid")
    assert cp_settings.config_from_settings(settings, "cell").cell == CellPatcherConfig().cell
    path = cp_settings.save_settings({"common": {"output_dir": "out"}}, tmp_path / "common_only.toml")
    assert cp_settings.config_from_settings(cp_settings.load_settings(path), "random").common.output_dir == "out"
