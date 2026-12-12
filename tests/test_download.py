"""Tests for the Open-Meteo downloader (TASKS.md T2.3)."""

from __future__ import annotations

import copy
import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloudcast.data.download import (
    ARCHIVE_API_URL,
    DownloadError,
    _request_params,
    block_to_frame,
    date_chunks,
    plan_download,
    resolve_variables,
    run,
)
from tests.helpers import VALID_SITE, write_yaml


class _Variable:
    def __init__(self, values: list[float]) -> None:
        self.values = np.asarray(values)

    def ValuesAsNumpy(self):
        return self.values

    def ValuesInt64AsNumpy(self):
        return self.values.astype("int64")


class _Block:
    def __init__(self, start: datetime, end: datetime, interval: int, columns: dict) -> None:
        self.start = start
        self.end = end
        self.interval = interval
        self.columns = columns

    def VariablesLength(self) -> int:
        return len(self.columns)

    def Time(self) -> int:
        return int(self.start.timestamp())

    def TimeEnd(self) -> int:
        return int(self.end.timestamp())

    def Interval(self) -> int:
        return self.interval

    def Variables(self, position: int) -> _Variable:
        return _Variable(list(self.columns.values())[position])


class _Response:
    def __init__(self, block: _Block) -> None:
        self.block = block

    def Timezone(self) -> bytes:
        return b"Etc/UTC"

    def Latitude(self) -> float:
        return 12.0

    def Longitude(self) -> float:
        return 34.0

    def Elevation(self) -> float:
        return 100.0

    def TimezoneAbbreviation(self) -> bytes:
        return b"UTC"

    def UtcOffsetSeconds(self) -> int:
        return 0

    def Hourly(self) -> _Block:
        return self.block

    def Daily(self) -> _Block:
        return self.block


class FakeClient:
    """Returns deterministic values for the requested date range."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def weather_api(self, url: str, params: dict):
        self.calls.append((url, copy.deepcopy(params)))
        start = date.fromisoformat(params["start_date"])
        end = date.fromisoformat(params["end_date"])
        index = pd.date_range(
            start=datetime.combine(start, time.min, tzinfo=UTC),
            end=datetime.combine(end + timedelta(days=1), time.min, tzinfo=UTC),
            freq="h",
            inclusive="left",
        )
        values = (np.arange(len(index)) % 101).astype(float)
        columns = {name: values for name in params.get("hourly", [])}
        block = _Block(
            index[0].to_pydatetime(), index[-1].to_pydatetime() + timedelta(hours=1), 3600, columns
        )
        return [_Response(block) for _ in params["models"]]


def test_date_chunks_covers_range() -> None:
    chunks = date_chunks(date(2020, 1, 1), date(2020, 1, 5), 2)
    assert chunks == [
        (date(2020, 1, 1), date(2020, 1, 2)),
        (date(2020, 1, 3), date(2020, 1, 4)),
        (date(2020, 1, 5), date(2020, 1, 5)),
    ]
    assert date_chunks(date(2020, 1, 1), date(2020, 1, 2), 0) == [
        (date(2020, 1, 1), date(2020, 1, 2))
    ]
    with pytest.raises(DownloadError, match="after end_date"):
        date_chunks(date(2020, 1, 2), date(2020, 1, 1), 1)


def test_resolve_variables_uses_presets_and_warns_on_typo() -> None:
    presets = {"hourly": {"ml_core": ["cloud_cover", "temperature_2m"]}}
    assert resolve_variables("ml_core", presets["hourly"], "hourly") == (
        "cloud_cover",
        "temperature_2m",
    )
    assert resolve_variables("cloud_cover, rain", presets["hourly"], "hourly") == (
        "cloud_cover",
        "rain",
    )
    with pytest.warns(UserWarning, match="not a preset"):
        assert resolve_variables("cloud_cover", presets["hourly"], "hourly") == ("cloud_cover",)


def test_plan_download_resolves_site_and_variables(repo: Path) -> None:
    plan = plan_download(
        "test_site",
        repo,
        start_date=date(2020, 1, 1),
        end_date=date(2020, 1, 3),
        chunk_days=2,
    )
    assert plan.site.site_id == "test_site"
    assert plan.hourly == ("cloud_cover",)
    assert plan.daily == ()
    assert len(plan.requests) == 2
    assert plan.out_dir == repo / "data" / "test_site" / "raw" / "api"
    assert [path.name for path in plan.output_paths()] == [
        "test_site_2020-01-01_2020-01-03_hourly_era5.csv",
        "test_site_2020-01-01_2020-01-03_meta.json",
    ]


def test_plan_download_rejects_negative_chunk(repo: Path) -> None:
    with pytest.raises(DownloadError, match="chunk_days"):
        plan_download("test_site", repo, chunk_days=-1)


def test_plan_falls_back_to_data_hourly(repo: Path) -> None:
    site = {key: value for key, value in VALID_SITE.items() if key != "hourly"}
    write_yaml(repo / "configs" / "sites" / "test_site.yaml", site)
    plan = plan_download("test_site", repo)
    assert plan.hourly == ("cloud_cover",)


def test_request_params_are_copied_from_the_config(repo: Path) -> None:
    plan = plan_download("test_site", repo, start_date=date(2020, 1, 1))
    params = _request_params(
        plan, plan.start_date, plan.end_date, {"hourly": plan.hourly, "daily": plan.daily}
    )
    assert params["latitude"] == plan.site.latitude
    assert params["longitude"] == plan.site.longitude
    assert params["models"] == ["era5"]
    assert params["hourly"] == ["cloud_cover"]
    assert "daily" not in params


def test_block_to_frame_maps_by_position() -> None:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    block = _Block(
        start,
        start + timedelta(hours=2),
        3600,
        {"cloud_cover": [10.0, 20.0], "temperature_2m": [25.0, 26.0]},
    )
    frame = block_to_frame(block, ("cloud_cover", "temperature_2m"), "Etc/UTC")
    assert list(frame.columns) == ["time_utc", "time_local", "cloud_cover", "temperature_2m"]
    assert frame["cloud_cover"].tolist() == [10.0, 20.0]
    assert frame["time_utc"].dt.tz is not None


def test_run_writes_csv_meta_and_never_overwrites(repo: Path) -> None:
    plan = plan_download(
        "test_site",
        repo,
        start_date=date(2020, 1, 1),
        end_date=date(2020, 1, 3),
        chunk_days=2,
    )
    client = FakeClient()
    written = run(plan, client=client)

    csv_path = plan.out_dir / "test_site_2020-01-01_2020-01-03_hourly_era5.csv"
    meta_path = plan.out_dir / "test_site_2020-01-01_2020-01-03_meta.json"
    assert csv_path in written and meta_path in written
    assert [call[0] for call in client.calls] == [ARCHIVE_API_URL, ARCHIVE_API_URL]

    frame = pd.read_csv(csv_path)
    assert len(frame) == 72  # three days, two requests, no duplicate boundary hour
    assert list(frame.columns) == ["time_utc", "time_local", "cloud_cover"]
    assert frame["time_utc"].is_monotonic_increasing

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["download_version"] == 1
    assert meta["request"]["models"] == ["era5"]
    assert meta["variables"]["hourly"] == ["cloud_cover"]
    assert meta["per_model_grid_info"]["era5"]["timezone"] == "Etc/UTC"

    before = csv_path.read_bytes()
    calls = len(client.calls)
    assert run(plan, client=client) == []  # existing files are skipped without requests
    assert len(client.calls) == calls
    assert csv_path.read_bytes() == before
