"""Previous Runs NWP data, causal lead selection and dataset wiring (T7.1)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloudcast.data.nwp import (
    NWP_REQUEST_TIMEOUT_SECONDS,
    NwpError,
    _default_fetcher,
    _retry_delay,
    build_nwp_horizon_features,
    clean_nwp,
    download_nwp,
    load_nwp_table,
    maybe_site_nwp_features,
    parse_nwp_chunk,
    plan_nwp_download,
    raw_chunk_path,
    request_params,
    select_lead_for_horizon,
)
from cloudcast.features.dataset import HORIZON_COLUMN, ISSUE_TIME_COLUMN, build_direct_dataset
from cloudcast.features.lags import build_issue_features
from cloudcast.utils.config import ConfigError, load_model_config, load_nwp, project_root
from tests.helpers import make_features_config, make_site, synthetic_hourly_table, write_yaml


def _write_nwp_config(repo: Path, **overrides) -> None:
    raw = {
        "api_url": "https://example.test/v1/forecast",
        "model": "best_match",
        "variables": ["cloud_cover", "temperature_2m"],
        "lead_days": [1, 2, 7],
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
        "chunk_days": 0,
        "sleep_seconds": 0,
        "retries": 1,
        "backoff_factor": 0,
        "paths": {
            "raw": "data/{site_id}/raw/nwp",
            "interim": "data/{site_id}/interim",
            "output_file": "nwp_hourly.parquet",
        },
    }
    raw.update(overrides)
    write_yaml(repo / "configs" / "nwp.yaml", raw)


def _fake_response(times: list[str]) -> dict:
    hours = len(times)
    hourly: dict[str, object] = {"time": times}
    for variable in ("cloud_cover", "temperature_2m"):
        for lead in (1, 2, 7):
            field = f"{variable}_previous_day{lead}"
            if variable == "temperature_2m" and lead == 7:
                continue  # exercise missing-field handling
            base = 10.0 * lead if variable == "cloud_cover" else 20.0 + lead
            hourly[field] = [base] * hours
    # Out-of-range cloud value for clipping.
    if len(times) > 0:
        hourly["cloud_cover_previous_day1"] = [120.0] + [10.0] * (hours - 1)
    return {"hourly": hourly}


def test_shipped_nwp_config_loads() -> None:
    config = load_nwp(project_root())
    assert config.api_url == "https://previous-runs-api.open-meteo.com/v1/forecast"
    assert config.model == "best_match"
    assert "cloud_cover" in config.variables
    assert config.lead_days == (1, 2, 3, 4, 5, 6, 7)
    assert config.start_date == date(2024, 1, 1)
    assert config.end_date is None
    assert config.chunk_days == 365
    assert config.sleep_seconds == 5.0
    assert config.retries == 5
    assert config.backoff_factor == 5.0


def test_default_nwp_fetcher_retries_429_with_delay(monkeypatch) -> None:
    calls: list[dict] = []
    sleeps: list[float] = []

    class Response:
        def __init__(
            self, status: int, *, headers: dict | None = None, payload: dict | None = None
        ):
            self.status_code = status
            self.headers = headers or {}
            self._payload = payload or {}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                import requests

                error = requests.HTTPError(f"{self.status_code} error")
                error.response = self
                raise error

        def json(self) -> dict:
            return self._payload

    responses = [
        Response(429, headers={"Retry-After": "12"}),
        Response(429),
        Response(200, payload={"hourly": {"time": []}}),
    ]

    def fake_get(url: str, *, params: dict, timeout: float) -> Response:
        calls.append({"url": url, "params": params, "timeout": timeout})
        return responses.pop(0)

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("cloudcast.data.nwp.time.sleep", lambda seconds: sleeps.append(seconds))
    payload = _default_fetcher(
        "https://example.test/v1/forecast",
        {"hourly": ["cloud_cover_previous_day1"]},
        retries=2,
        backoff_factor=0.5,
    )
    assert payload == {"hourly": {"time": []}}
    assert len(calls) == 3
    assert all(call["timeout"] == NWP_REQUEST_TIMEOUT_SECONDS for call in calls)
    # First wait uses Retry-After (12s overrides 0.5s), second uses exponential 1s.
    assert sleeps == [12.0, 1.0]


def test_retry_delay_uses_exponential_backoff_without_retry_after() -> None:
    class Response:
        headers = {"Retry-After": "not-a-number"}

    import requests

    error = requests.HTTPError("429")
    error.response = Response()
    assert _retry_delay(error, attempt=2, backoff_factor=5.0) == 20.0
    assert _retry_delay(RuntimeError("timeout"), attempt=1, backoff_factor=5.0) == 10.0


def test_default_nwp_fetcher_does_not_retry_bad_request(monkeypatch) -> None:
    calls: list[int] = []

    class Response:
        status_code = 400
        headers: dict = {}

        def raise_for_status(self) -> None:
            import requests

            error = requests.HTTPError("400 Client Error")
            error.response = self
            raise error

    def fake_get(url: str, *, params: dict, timeout: float) -> Response:
        calls.append(1)
        return Response()

    monkeypatch.setattr("requests.get", fake_get)
    with pytest.raises(NwpError, match="400 Client Error"):
        _default_fetcher(
            "https://example.test/v1/forecast",
            {"hourly": []},
            retries=5,
            backoff_factor=5.0,
        )
    assert len(calls) == 1


def test_shipped_nwp_model_config_enables_nwp_features() -> None:
    root = project_root()
    model = load_model_config(Path("configs/lgbm_nwp.yaml"), root)
    assert model.model == "lightgbm"
    assert model.experiment_name == "lgbm_nwp"
    assert model.use_nwp is True
    assert model.targets == ("cloud_cover",)
    assert load_model_config(Path("configs/lgbm_baseline.yaml"), root).use_nwp is False


def test_nwp_config_rejects_bad_values(repo: Path) -> None:
    _write_nwp_config(repo, variables=[])
    with pytest.raises(ConfigError, match="variables"):
        load_nwp(repo)
    _write_nwp_config(repo, lead_days=[0])
    with pytest.raises(ConfigError, match="lead_days"):
        load_nwp(repo)
    _write_nwp_config(repo, lead_days=[8])
    with pytest.raises(ConfigError, match="<= 7"):
        load_nwp(repo)
    _write_nwp_config(repo, chunk_days=-1)
    with pytest.raises(ConfigError, match="chunk_days"):
        load_nwp(repo)


def test_plan_and_request_params_split_chunks(repo: Path) -> None:
    _write_nwp_config(repo, chunk_days=2)
    plan = plan_nwp_download("test_site", repo)
    assert plan.start_date == date(2024, 1, 1)
    assert plan.end_date == date(2024, 1, 2)
    assert plan.requests == [(date(2024, 1, 1), date(2024, 1, 2))]
    assert plan.raw_dir == repo / "data" / "test_site" / "raw" / "nwp"
    assert raw_chunk_path(plan.raw_dir, date(2024, 1, 1), date(2024, 1, 2)).name == (
        "nwp_2024-01-01_2024-01-02.json"
    )

    params = request_params(plan.site, plan.config, date(2024, 1, 1), date(2024, 1, 2))
    assert params["timezone"] == "UTC"
    assert params["models"] == ["best_match"]
    assert params["latitude"] == plan.site.latitude
    assert params["longitude"] == plan.site.longitude
    assert "cloud_cover_previous_day1" in params["hourly"]
    assert "temperature_2m_previous_day7" in params["hourly"]
    assert len(params["hourly"]) == 2 * 3
    assert len(set(params["hourly"])) == len(params["hourly"])

    with pytest.raises(NwpError):
        plan_nwp_download("test_site", repo, start_date=date(2024, 1, 2), end_date=date(2024, 1, 1))


def test_download_clean_nwp_and_make_interim_idempotent(repo: Path) -> None:
    _write_nwp_config(repo)
    times = [
        timestamp.isoformat()
        for timestamp in pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    ]
    calls: list[dict] = []

    def fake_fetcher(url: str, params: dict):
        calls.append({"url": url, "params": params})
        return _fake_response(times)

    written = download_nwp("test_site", repo, fetcher=fake_fetcher)
    assert len(written) == 1
    chunk = written[0]
    assert chunk.is_file()
    payload = __import__("json").loads(chunk.read_text(encoding="utf-8"))
    assert payload["site_id"] == "test_site"
    assert payload["request"]["timezone"] == "UTC"
    assert "hourly" in payload["response"]
    # Second download skips the immutable existing chunk.
    assert download_nwp("test_site", repo, fetcher=fake_fetcher) == []
    assert len(calls) == 1

    table, report, path = clean_nwp("test_site", repo)
    assert path.is_file()
    assert report["rows"] == 48
    assert report["columns"] == 6
    assert report["missing_hours"] == 0
    assert report["duplicates_dropped"] == 0
    assert "temperature_2m_previous_day7" in report["missing_fields"]
    assert report["clipped_counts"]["nwp_cloud_cover_lead_1d"] == 1
    assert set(table.columns) == {
        "time_utc",
        "nwp_cloud_cover_lead_1d",
        "nwp_cloud_cover_lead_2d",
        "nwp_cloud_cover_lead_7d",
        "nwp_temperature_2m_lead_1d",
        "nwp_temperature_2m_lead_2d",
        "nwp_temperature_2m_lead_7d",
    }
    assert table["nwp_cloud_cover_lead_1d"].iloc[0] == pytest.approx(100.0)
    assert table["nwp_temperature_2m_lead_7d"].isna().all()
    loaded = load_nwp_table("test_site", repo)
    assert loaded.index.name == "time_utc"
    assert len(loaded) == 48
    assert loaded.index.tz is not None
    assert report["missing_by_column"]["nwp_temperature_2m_lead_7d"] == 48


def test_parse_and_clean_nwp_errors(repo: Path) -> None:
    _write_nwp_config(repo)
    with pytest.raises(NwpError, match="raw NWP directory not found"):
        clean_nwp("test_site", repo)
    raw_dir = repo / "data" / "test_site" / "raw" / "nwp"
    raw_dir.mkdir(parents=True)
    bad = raw_dir / "nwp_2024-01-01_2024-01-02.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(NwpError, match="not valid JSON"):
        clean_nwp("test_site", repo)
    bad.write_text(
        '{"hourly": {"time": ["2024-01-01T00:00"], "cloud_cover_previous_day1": [1, 2]}}'
    )
    config = load_nwp(repo)
    with pytest.raises(NwpError, match="has 2 values for 1 times"):
        parse_nwp_chunk(bad, config)
    bad.unlink()
    with pytest.raises(NwpError, match="no raw NWP files"):
        clean_nwp("test_site", repo)


def test_select_lead_for_horizon_is_causal() -> None:
    leads = (1, 2, 7)
    assert select_lead_for_horizon(1, leads) == 1
    assert select_lead_for_horizon(24, leads) == 1
    assert select_lead_for_horizon(25, leads) == 2
    assert select_lead_for_horizon(48, leads) == 2
    assert select_lead_for_horizon(49, leads) == 7
    assert select_lead_for_horizon(168, leads) == 7
    with pytest.raises(NwpError, match="lead >= 8"):
        select_lead_for_horizon(169, leads)
    with pytest.raises(NwpError, match="horizon must be >= 1"):
        select_lead_for_horizon(0, leads)
    with pytest.raises(NwpError, match="lead_days must not be empty"):
        select_lead_for_horizon(1, ())


def test_build_nwp_horizon_features_selects_lead_by_horizon() -> None:
    index = pd.date_range("2024-01-01", periods=72, freq="h", tz="UTC", name="time_utc")
    table = pd.DataFrame(
        {
            "nwp_cloud_cover_lead_1d": np.arange(len(index), dtype=float),
            "nwp_cloud_cover_lead_2d": np.arange(len(index), dtype=float) + 1000.0,
            "nwp_cloud_cover_lead_7d": np.arange(len(index), dtype=float) + 7000.0,
        },
        index=index,
    )
    horizons = (1, 24, 25)
    features = build_nwp_horizon_features(table, horizons, ("cloud_cover",), (1, 2, 7))
    assert list(features.columns) == ["issue_time", "horizon_h", "nwp_cloud_cover"]
    assert features["horizon_h"].value_counts().to_dict() == {1: 72, 24: 72, 25: 72}
    # For each emitted row, issue + horizon is the target valid time; value comes
    # from the smallest lead with 24*lead >= horizon (causal release <= issue).
    for row in features.itertuples(index=False):
        target = row.issue_time + pd.Timedelta(hours=int(row.horizon_h))
        if target not in table.index:
            continue
        lead = select_lead_for_horizon(int(row.horizon_h), (1, 2, 7))
        expected = table.loc[target, f"nwp_cloud_cover_lead_{lead}d"]
        assert row.nwp_cloud_cover == pytest.approx(expected)
    h25 = features.loc[features["horizon_h"] == 25].iloc[0]
    assert h25["nwp_cloud_cover"] >= 1000.0

    with pytest.raises(NwpError, match="unique and sorted"):
        build_nwp_horizon_features(
            pd.concat([table, table.iloc[:1]]),
            (1,),
            ("cloud_cover",),
            (1, 2, 7),
        )
    with pytest.raises(NwpError, match="missing"):
        build_nwp_horizon_features(table, (1,), ("precipitation",), (1, 2, 7))
    with pytest.raises(NwpError, match="variables must be non-empty"):
        build_nwp_horizon_features(table, (1,), (), (1, 2, 7))


def test_maybe_site_nwp_features_requires_interim_when_config_exists(repo: Path) -> None:
    _write_nwp_config(repo)
    with pytest.raises(NwpError, match="use_nwp is true"):
        maybe_site_nwp_features("test_site", (1, 24), repo)
    # With the interim parquet present it returns features + config.
    interim = repo / "data" / "test_site" / "interim"
    interim.mkdir(parents=True)
    time = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    pd.DataFrame(
        {
            "time_utc": time,
            "nwp_cloud_cover_lead_1d": 10.0,
            "nwp_cloud_cover_lead_2d": 20.0,
            "nwp_cloud_cover_lead_7d": 70.0,
            "nwp_temperature_2m_lead_1d": 280.0,
            "nwp_temperature_2m_lead_2d": 281.0,
            "nwp_temperature_2m_lead_7d": 282.0,
        }
    ).to_parquet(interim / "nwp_hourly.parquet", index=False)
    result = maybe_site_nwp_features("test_site", (1, 24), repo)
    assert result is not None
    features, config = result
    assert config.model == "best_match"
    assert set(features["horizon_h"]) == {1, 24}
    assert {"nwp_cloud_cover", "nwp_temperature_2m"} <= set(features.columns)


def test_direct_dataset_aligns_horizon_features_by_issue_time() -> None:
    table = synthetic_hourly_table()
    config = make_features_config()
    site = make_site()
    issue, _ = build_issue_features(table, config, site)
    chosen_issue = issue.index[:10]
    horizon_rows = []
    for horizon in (1, 3):
        for position, issue_time in enumerate(chosen_issue):
            horizon_rows.append(
                {
                    ISSUE_TIME_COLUMN: issue_time,
                    HORIZON_COLUMN: horizon,
                    "nwp_cloud_cover": float(horizon * 100 + position),
                }
            )
    horizon_features = pd.DataFrame(horizon_rows)
    dataset = build_direct_dataset(
        issue,
        table,
        config,
        site,
        [1, 3],
        issue_index=chosen_issue,
        targets=["cloud_cover"],
        horizon_features=horizon_features,
    )
    assert "nwp_cloud_cover" in dataset.feature_names
    row = dataset.frame.iloc[0]
    assert row["horizon_h"] == 1
    assert row["nwp_cloud_cover"] == pytest.approx(100.0)

    bad_missing = horizon_features.drop(columns=[HORIZON_COLUMN])
    with pytest.raises(ValueError, match="missing required column"):
        build_direct_dataset(
            issue,
            table,
            config,
            site,
            [1, 3],
            issue_index=chosen_issue,
            targets=["cloud_cover"],
            horizon_features=bad_missing,
        )
    duplicate = pd.concat([horizon_features, horizon_features.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate issue_time"):
        build_direct_dataset(
            issue,
            table,
            config,
            site,
            [1, 3],
            issue_index=chosen_issue,
            targets=["cloud_cover"],
            horizon_features=duplicate,
        )
    overlapping = horizon_features.assign(**{str(issue.columns[0]): 1.0})
    with pytest.raises(ValueError, match="duplicates existing feature"):
        build_direct_dataset(
            issue,
            table,
            config,
            site,
            [1, 3],
            issue_index=chosen_issue,
            targets=["cloud_cover"],
            horizon_features=overlapping,
        )
