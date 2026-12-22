"""Config loading: valid files, rejected files and derived invariants."""

from __future__ import annotations

from pathlib import Path

import pytest

from cloudcast.utils.config import (
    ConfigError,
    load_data,
    load_deep_model_config,
    load_features,
    load_model_config,
    load_site,
    load_train,
    project_root,
)
from tests.helpers import VALID_SITE, write_yaml


def test_project_root_finds_pyproject_from_nested_dir(repo: Path) -> None:
    nested = repo / "src" / "cloudcast"
    nested.mkdir(parents=True)
    assert project_root(nested) == repo


def test_project_root_raises_without_pyproject(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="pyproject.toml not found"):
        project_root(tmp_path)


def test_load_site_returns_documented_site_facts(repo: Path) -> None:
    site = load_site("test_site", repo)
    assert site.site_id == "test_site"
    assert (site.latitude, site.longitude) == (12.34, 56.78)
    assert site.elevation_m == 100.0
    assert site.timezone == "Etc/UTC"
    assert site.hourly == ("ml_core",)
    assert site.daily == ()
    assert site.source == "era5"
    assert site.raw_dir(repo) == repo / "data" / "test_site" / "raw" / "api"


def test_load_site_splits_comma_variables(repo: Path) -> None:
    data = dict(VALID_SITE, hourly="cloud_cover, cloud_cover_low")
    write_yaml(repo / "configs" / "sites" / "test_site.yaml", data)
    assert load_site("test_site", repo).hourly == ("cloud_cover", "cloud_cover_low")


def test_source_is_none_when_download_mixes_models(repo: Path) -> None:
    data = dict(VALID_SITE, models=["era5", "ecmwf_ifs"])
    write_yaml(repo / "configs" / "sites" / "test_site.yaml", data)
    assert load_site("test_site", repo).source is None


def test_load_site_download_defaults(repo: Path) -> None:
    site = load_site("test_site", repo)
    assert site.chunk_days == 365
    assert site.sleep_seconds == 0.5
    assert site.drop_empty_columns is True
    assert (site.retries, site.backoff_factor) == (5, 0.2)
    assert site.cache_enabled is True
    assert site.cache_path == ".cache/openmeteo"
    assert site.cache_expire_after == -1


def test_load_site_parses_download_options(repo: Path) -> None:
    data = dict(
        VALID_SITE,
        chunk_days=30,
        sleep_seconds=0,
        drop_empty_columns="false",
        retries=2,
        backoff_factor=0.1,
        cache={"enabled": "no", "path": "cache/om", "expire_after": 60},
    )
    write_yaml(repo / "configs" / "sites" / "test_site.yaml", data)
    site = load_site("test_site", repo)
    assert site.chunk_days == 30
    assert site.drop_empty_columns is False
    assert (site.retries, site.backoff_factor) == (2, 0.1)
    assert site.cache_enabled is False
    assert site.cache_path == "cache/om"
    assert site.cache_expire_after == 60


def test_unknown_site_lists_available(repo: Path) -> None:
    with pytest.raises(ConfigError, match=r"available: \['test_site'\]"):
        load_site("nope", repo)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"latitude": 95.0}, "latitude"),
        ({"longitude": -200.0}, "longitude"),
        ({"timezone": "Mars/Olympus"}, "timezone"),
        ({"start_date": "2026-11-20"}, "after end_date"),
        ({"models": []}, "models"),
        ({"models": ["not_a_source"]}, "unknown source"),
        ({"layout": "tall"}, "layout"),
        ({"site_id": "other"}, "does not match file name"),
    ],
)
def test_load_site_rejects_invalid_values(repo: Path, override: dict, message: str) -> None:
    write_yaml(repo / "configs" / "sites" / "test_site.yaml", dict(VALID_SITE, **override))
    with pytest.raises(ConfigError, match=message):
        load_site("test_site", repo)


def test_load_site_requires_dates(repo: Path) -> None:
    data = {k: v for k, v in VALID_SITE.items() if k != "start_date"}
    write_yaml(repo / "configs" / "sites" / "test_site.yaml", data)
    with pytest.raises(ConfigError, match="start_date"):
        load_site("test_site", repo)


def test_load_features_derives_purge_gap(repo: Path) -> None:
    features = load_features(repo)
    assert features.targets == ("cloud_cover", "cloud_cover_low")
    # max(horizons_h) + max(lags_h) = 24 + 168
    assert features.purge_gap_h == 192


def test_load_features_rejects_unknown_target(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "features.yaml",
        {"targets": ["temperature_2m"], "horizons_h": [1], "lags_h": [1], "rolling_windows_h": [3]},
    )
    with pytest.raises(ConfigError, match="targets"):
        load_features(repo)


def test_load_features_rejects_zero_horizon(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "features.yaml",
        {"targets": ["cloud_cover"], "horizons_h": [0], "lags_h": [1], "rolling_windows_h": [3]},
    )
    with pytest.raises(ConfigError, match="horizons_h"):
        load_features(repo)


def test_load_data_reads_presets(repo: Path) -> None:
    data = load_data(repo)
    assert data.source == "era5"
    assert data.variables_file == repo / "configs" / "variables.yaml"


def test_load_data_rejects_unknown_source(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "data.yaml",
        {"source": "era7", "variables_file": "configs/variables.yaml"},
    )
    with pytest.raises(ConfigError, match="source"):
        load_data(repo)


def test_load_data_requires_preset_file(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "data.yaml",
        {"source": "era5", "variables_file": "configs/missing.yaml"},
    )
    with pytest.raises(ConfigError, match="presets file"):
        load_data(repo)


def test_load_model_config_parses_optional_shap_rows(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "lgbm_test.yaml",
        {
            "model": "lightgbm",
            "targets": ["cloud_cover"],
            "params": {"num_leaves": 15},
            "importance_type": "split",
            "shap_max_rows": 500,
            "seed": 1,
        },
    )
    model = load_model_config("configs/lgbm_test.yaml", repo)
    assert model.model == "lightgbm"
    assert model.shap_max_rows == 500
    assert model.importance_type == "split"
    assert model.max_train_rows is None


def test_load_model_config_rejects_bad_shap_rows(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "lgbm_test.yaml",
        {"model": "lightgbm", "targets": ["cloud_cover"], "shap_max_rows": 0},
    )
    with pytest.raises(ConfigError, match="shap_max_rows"):
        load_model_config("configs/lgbm_test.yaml", repo)


def test_load_model_config_parses_calibrate_bias(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "lgbm_test.yaml",
        {"model": "lightgbm", "targets": ["cloud_cover"], "calibrate_bias": "yes"},
    )
    assert load_model_config("configs/lgbm_test.yaml", repo).calibrate_bias is True
    write_yaml(
        repo / "configs" / "lgbm_test.yaml",
        {"model": "lightgbm", "targets": ["cloud_cover"]},
    )
    assert load_model_config("configs/lgbm_test.yaml", repo).calibrate_bias is False


@pytest.mark.parametrize(
    "name",
    [
        "ridge_baseline.yaml",
        "lgbm_baseline.yaml",
        "lgbm_l2.yaml",
        "lgbm_all_targets.yaml",
        "lgbm_search.yaml",
        "lgbm_search_long.yaml",
        "lgbm_calibrated.yaml",
    ],
)
def test_shipped_model_configs_load(name: str) -> None:
    model = load_model_config(Path("configs") / name, project_root())
    assert model.model in ("ridge", "lightgbm")
    assert model.multi_horizon == "per_horizon"


def test_load_train_defaults(repo: Path) -> None:
    train = load_train(repo)
    assert train.seed == 0
    assert train.device == "cpu"
    assert (train.val_years, train.test_years) == (2, 2)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"device": "tpu"}, "device"),
        ({"seed": -1}, "seed"),
        ({"val_years": 0}, "val_years"),
    ],
)
def test_load_train_rejects_invalid_values(repo: Path, override: dict, message: str) -> None:
    data = {"seed": 0, "device": "cpu", "val_years": 2, "test_years": 2, **override}
    write_yaml(repo / "configs" / "train.yaml", data)
    with pytest.raises(ConfigError, match=message):
        load_train(repo)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1..168", tuple(range(1, 169))),
        ("1-3", (1, 2, 3)),
        ("1:3", (1, 2, 3)),
        ("1, 6, 24", (1, 6, 24)),
        ([1, 3, 24], (1, 3, 24)),
    ],
)
def test_load_model_config_parses_horizon_override(repo: Path, value, expected) -> None:
    write_yaml(
        repo / "configs" / "ridge_horizons.yaml",
        {"model": "ridge", "targets": ["cloud_cover"], "horizons_h": value},
    )
    config = load_model_config("configs/ridge_horizons.yaml", repo)
    assert config.horizons_h == expected


def test_load_model_config_defaults_horizon_override_to_none(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "ridge_horizons.yaml",
        {"model": "ridge", "targets": ["cloud_cover"]},
    )
    assert load_model_config("configs/ridge_horizons.yaml", repo).horizons_h is None


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (0, "must be a non-empty list"),
        ("bogus", "must be a list of hours"),
        ("168..1", "range start"),
        ("0..5", "must be >= 1"),
        ([1, 1, 2], "duplicate horizons"),
        ([0, 1], "must be"),
    ],
)
def test_load_model_config_rejects_bad_horizon_override(repo: Path, value, message: str) -> None:
    write_yaml(
        repo / "configs" / "ridge_horizons.yaml",
        {"model": "ridge", "targets": ["cloud_cover"], "horizons_h": value},
    )
    with pytest.raises(ConfigError, match=message):
        load_model_config("configs/ridge_horizons.yaml", repo)


def test_tcn_7day_config_extends_purge_gap_to_336_hours() -> None:
    from dataclasses import replace

    model = load_deep_model_config(Path("configs/tcn_7day.yaml"), project_root())
    assert model.model == "tcn"
    assert model.name == "tcn_7day"
    assert model.horizons_h is not None
    assert len(model.horizons_h) == 168
    assert model.horizons_h[0] == 1 and model.horizons_h[-1] == 168
    features = replace(load_features(project_root()), horizons_h=model.horizons_h)
    assert features.purge_gap_h == 336


def test_dlinear_7day_config_uses_full_week_window_and_336_hour_purge_gap() -> None:
    from dataclasses import replace

    model = load_deep_model_config(Path("configs/dlinear_7day.yaml"), project_root())
    assert model.model == "dlinear"
    assert model.name == "dlinear_7day"
    assert model.window_h == 168
    assert model.horizons_h is not None
    assert len(model.horizons_h) == 168
    assert model.params["moving_avg"] == 25
    assert model.params["hidden_size"] == 48
    features = replace(load_features(project_root()), horizons_h=model.horizons_h)
    assert features.purge_gap_h == 336


@pytest.mark.parametrize(
    ("name", "model"),
    [("lstm_7day.yaml", "lstm"), ("gru_7day.yaml", "gru")],
)
def test_rnn_7day_configs_use_baseline_window_and_336_hour_purge_gap(name: str, model: str) -> None:
    from dataclasses import replace

    config = load_deep_model_config(Path("configs") / name, project_root())
    assert config.model == model
    assert config.name == f"{model}_7day"
    assert config.window_h == 48
    assert config.horizons_h is not None
    assert len(config.horizons_h) == 168
    assert config.horizons_h[0] == 1 and config.horizons_h[-1] == 168
    features = replace(load_features(project_root()), horizons_h=config.horizons_h)
    assert features.purge_gap_h == 336


def test_lgbm_7day_config_uses_per_horizon_models_and_336_hour_purge_gap() -> None:
    from dataclasses import replace

    model = load_model_config(Path("configs/lgbm_7day.yaml"), project_root())
    assert model.model == "lightgbm"
    assert model.name == "lgbm_7day"
    assert model.multi_horizon == "per_horizon"
    assert model.horizons_h is not None
    assert len(model.horizons_h) == 168
    assert model.horizons_h[0] == 1 and model.horizons_h[-1] == 168
    features = replace(load_features(project_root()), horizons_h=model.horizons_h)
    assert features.purge_gap_h == 336
