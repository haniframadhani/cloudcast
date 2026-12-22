"""Local Streamlit GUI helpers and rendering stubs (TASKS.md T8.5)."""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from cloudcast import gui
from cloudcast.gui_app import render_forecast
from cloudcast.utils.config import load_site
from tests.helpers import VALID_SITE, make_site, write_yaml


def _write_model(
    repo: Path,
    version: str,
    *,
    horizons: list[int] | None = None,
    mae: float = 10.0,
    active: bool = False,
) -> Path:
    directory = repo / "models" / VALID_SITE["site_id"] / version
    directory.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "bundle_version": 1,
        "kind": "sequence",
        "version": version,
        "site_id": VALID_SITE["site_id"],
        "model": "tcn",
        "exported_utc": "2026-12-21T00:00:00Z",
    }
    if horizons is not None:
        manifest["horizons_h"] = horizons
    (directory / "bundle.json").write_text(json.dumps(manifest), encoding="utf-8")
    metrics = {
        "primary_targets": ["cloud_cover"],
        "target_metrics": {
            "cloud_cover": {"val": {"overall": {"mae": mae}}},
        },
    }
    if horizons is not None:
        metrics["horizons_h"] = horizons
    (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    if active:
        (directory.parent / "latest.json").write_text(
            json.dumps({"site_id": VALID_SITE["site_id"], "version": version}),
            encoding="utf-8",
        )
    return directory


def test_list_site_ids_lists_configs_sorted(repo: Path) -> None:
    write_yaml(
        repo / "configs" / "sites" / "alpha_site.yaml",
        {**VALID_SITE, "site_id": "alpha_site"},
    )
    assert gui.list_site_ids(repo) == ["alpha_site", "test_site"]
    assert gui.list_site_ids(repo / "missing") == []


def test_site_timezone_helpers_use_site_config_not_machine_timezone() -> None:
    site = make_site(timezone="America/New_York")
    winter = gui.to_site_timestamp("2026-01-15T12:00:00Z", site)
    summer = gui.to_site_timestamp("2026-07-15T12:00:00Z", site)
    assert winter.strftime("%Y-%m-%d %H:%M %Z") == "2026-01-15 07:00 EST"
    assert summer.strftime("%Y-%m-%d %H:%M %Z") == "2026-07-15 08:00 EDT"
    assert "America/New_York" in gui.site_timezone_label(site)
    assert gui.format_site_timestamp("2026-01-15T12:00:00Z", site) == "2026-01-15 07:00:00"
    # Naive timestamps are interpreted as UTC (internal convention).
    assert gui.format_site_timestamp("2026-01-15 12:00:00", site) == "2026-01-15 07:00:00"
    assert gui.format_site_timestamp(pd.NaT, site) == ""

    # UTC midnight displays as local morning without a numeric offset suffix.
    singapore = make_site(timezone="Asia/Singapore")
    assert gui.format_site_timestamp("2026-12-22T00:00:00Z", singapore) == "2026-12-22 08:00:00"
    assert gui.format_site_timestamp("2026-12-21T16:00:00Z", singapore) == "2026-12-22 00:00:00"

    auto = make_site(timezone="auto", longitude=30.0)
    assert gui.site_timezone_label(auto) == "UTC+02:00 (auto from longitude)"
    assert gui.to_site_timestamp("2026-01-15T12:00:00Z", auto).strftime("%H:%M") == "14:00"


def test_model_selection_helpers_use_exported_versions(repo: Path) -> None:
    _write_model(repo, "v1", horizons=[1, 24], mae=9.5, active=True)
    _write_model(repo, "v2", horizons=[1, 2, 3, 168], mae=10.5)
    rows = gui.available_models(VALID_SITE["site_id"], repo)
    assert [row["version"] for row in rows] == ["v2", "v1"]
    assert [row["active"] for row in rows] == [False, True]
    options = gui.model_option_map(rows)
    labels = list(options)
    assert options[labels[0]] == "v2"
    assert "v2" in labels[0] and "10.5000" in labels[0]
    assert options[labels[1]] == "v1"
    assert "active" in labels[1] and "9.5000" in labels[1]

    assert gui.model_horizons(VALID_SITE["site_id"], "v1", repo) == (1, 24)
    assert gui.model_horizons(VALID_SITE["site_id"], "v2", repo) == (1, 2, 3, 168)
    assert gui.model_manifest(VALID_SITE["site_id"], "v2", repo)["kind"] == "sequence"
    assert gui.model_horizons(VALID_SITE["site_id"], "missing", repo) is None
    assert gui.model_manifest(VALID_SITE["site_id"], "missing", repo) == {}


def test_model_option_map_includes_horizon_support_labels(repo: Path) -> None:
    _write_model(repo, "v_short", horizons=list(range(1, 25)), mae=9.0)
    _write_model(repo, "v_week", horizons=list(range(1, 169)), mae=12.0)
    rows = gui.available_models(VALID_SITE["site_id"], repo)
    horizons = {
        row["version"]: gui.model_horizons(VALID_SITE["site_id"], row["version"], repo)
        for row in rows
    }
    options = gui.model_option_map(rows, horizons)
    labels = {version: label for label, version in options.items()}
    assert "1-24 h" in labels["v_short"]
    assert "7-day" not in labels["v_short"]
    assert "1-168 h (7-day)" in labels["v_week"]


def test_horizon_support_and_warnings() -> None:
    assert gui.format_horizons((1, 2, 3, 24)) == "1-3, 24 h"
    assert gui.format_horizons([5]) == "5 h"
    assert gui.format_horizons(None) == "none"
    assert gui.seven_day_supported((1, 168)) is True
    assert gui.seven_day_supported((1, 24)) is False
    assert gui.seven_day_supported(None) is False
    assert gui.horizon_support_message(tuple(range(1, 169))) is None
    short = gui.horizon_support_message(tuple(range(1, 25)))
    assert short is not None
    assert "1-24 h" in short and "7-day" in short and "only" in short
    unknown = gui.horizon_support_message(None)
    assert unknown is not None and "unknown" in unknown


def test_group_forecast_by_local_day_builds_partial_day_tables_and_charts() -> None:
    site = make_site(timezone="Etc/UTC")
    frame = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(["2026-01-15T21:00:00Z"] * 4, utc=True),
            "target_time": pd.to_datetime(
                [
                    "2026-01-15T22:00:00Z",
                    "2026-01-15T23:00:00Z",
                    "2026-01-16T00:00:00Z",
                    "2026-01-16T00:00:00Z",
                ],
                utc=True,
            ),
            "horizon_h": [1, 2, 3, 3],
            "target": ["cloud_cover", "cloud_cover", "cloud_cover", "cloud_cover_low"],
            "y_pred": [10.0, 20.0, 30.0, 40.0],
        }
    )
    days = gui.group_forecast_by_local_day(frame, site)
    assert [day.day.isoformat() for day in days] == ["2026-01-15", "2026-01-16"]
    assert days[0].label == "2026-01-15 — partial day (2/24 h)"
    assert days[0].partial is True and days[0].hours == 2
    assert days[1].label == "2026-01-16 — partial day (1/24 h)"
    assert days[0].table["target_time"].tolist() == [
        "2026-01-15 22:00:00",
        "2026-01-15 23:00:00",
    ]
    assert "issue_time" in days[0].table.columns
    assert list(days[1].chart.columns) == ["cloud_cover", "cloud_cover_low"]
    assert days[1].chart.loc["2026-01-16 00:00:00", "cloud_cover"] == 30.0
    assert days[1].chart.loc["2026-01-16 00:00:00", "cloud_cover_low"] == 40.0
    assert days[0].chart.index.tolist() == [
        "2026-01-15 22:00:00",
        "2026-01-15 23:00:00",
    ]
    assert days[0].chart.index.name == "target_time"

    shifted_site = make_site(timezone="America/New_York")
    shifted = gui.group_forecast_by_local_day(frame, shifted_site)
    # 2026-01-15T23:00Z is 18:00 local on 2026-01-15; 2026-01-16T00:00Z is 19:00 local.
    assert [day.day.isoformat() for day in shifted] == ["2026-01-15"]
    assert shifted[0].hours == 3

    assert gui.group_forecast_by_local_day(pd.DataFrame(), site) == []
    assert gui.group_forecast_by_local_day(pd.DataFrame({"x": [1]}), site) == []


def test_issue_time_lag_warning() -> None:
    site = make_site(timezone="Etc/UTC")
    now = datetime(2026, 12, 21, 2, 30, tzinfo=UTC)
    warning = gui.issue_time_lag_warning("2026-12-21T00:00:00Z", site, now=now)
    assert warning is not None
    assert "2.5 h behind" in warning
    assert "2026-12-21 00:00:00" in warning
    assert "2026-12-21 02:30:00" in warning
    assert gui.issue_time_lag_warning("2026-12-21T01:30:00Z", site, now=now) is None
    assert gui.issue_time_lag_warning("2026-12-21T01:45:00Z", site, now=now) is None


class _FakeColumn:
    def __init__(self, st: _FakeStreamlit) -> None:
        self.st = st

    def __enter__(self) -> _FakeColumn:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class _FakeStreamlit:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def subheader(self, text: str) -> None:
        self.calls.append(("subheader", text))

    def write(self, text: str) -> None:
        self.calls.append(("write", text))

    def caption(self, text: str) -> None:
        self.calls.append(("caption", text))

    def warning(self, text: str) -> None:
        self.calls.append(("warning", text))

    def info(self, text: str) -> None:
        self.calls.append(("info", text))

    def dataframe(self, frame: pd.DataFrame, **kwargs: Any) -> None:
        self.calls.append(("dataframe", (frame, kwargs)))

    def line_chart(self, frame: pd.DataFrame, **kwargs: Any) -> None:
        self.calls.append(("line_chart", (frame, kwargs)))

    def echarts_chart(self, spec: dict[str, Any], **kwargs: Any) -> None:
        self.calls.append(("echarts_chart", (spec, kwargs)))

    def columns(self, count: int) -> list[_FakeColumn]:
        return [_FakeColumn(self) for _ in range(count)]

    def download_button(self, **kwargs: Any) -> None:
        self.calls.append(("download_button", kwargs))


def test_render_forecast_shows_site_time_days_warnings_and_downloads(
    repo: Path, tmp_path: Path
) -> None:
    site = load_site(VALID_SITE["site_id"], repo)
    frame = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(["2020-01-01T00:00:00Z"] * 3, utc=True),
            "target_time": pd.to_datetime(
                [
                    "2020-01-01T01:00:00Z",
                    "2020-01-01T02:00:00Z",
                    "2020-01-02T00:00:00Z",
                ],
                utc=True,
            ),
            "horizon_h": [1, 2, 24],
            "target": ["cloud_cover"] * 3,
            "y_pred": [10.0, 20.0, 30.0],
        }
    )
    files = {}
    for key, name in (
        ("csv", "forecast.csv"),
        ("json", "forecast.json"),
        ("markdown", "forecast.md"),
    ):
        path = tmp_path / name
        path.write_text(f"{key}\n", encoding="utf-8")
        files[key] = str(path)
    payload = {
        "site_id": VALID_SITE["site_id"],
        "version": "v1",
        "issue_time": "2020-01-01T00:00:00Z",
        "metadata": {
            "version": "v1",
            "model": "tcn",
            "kind": "sequence",
            "source": "era5",
            "backend": "onnx",
        },
        "warnings": ["bundle warning"],
        "frame": frame,
        "files": files,
    }
    st = _FakeStreamlit()
    render_forecast(st, payload, site)

    names = [name for name, _ in st.calls]
    assert "warning" in names
    warnings = [value for name, value in st.calls if name == "warning"]
    assert "bundle warning" in warnings
    assert any("behind current time" in value for value in warnings)
    subheaders = [value for name, value in st.calls if name == "subheader"]
    assert "Forecast" in subheaders
    assert "2020-01-01 — partial day (2/24 h)" in subheaders
    assert "2020-01-02 — partial day (1/24 h)" in subheaders
    dataframes = [value for name, value in st.calls if name == "dataframe"]
    assert len(dataframes) == 2
    assert dataframes[0][0]["target_time"].tolist()[0] == "2020-01-01 01:00:00"
    assert dataframes[0][1]["width"] == "stretch"
    assert dataframes[0][1]["alt"]
    charts = [value for name, value in st.calls if name == "echarts_chart"]
    assert len(charts) == 2
    assert charts[0][1]["width"] == "stretch"
    assert charts[0][1]["alt"]
    spec = charts[0][0]
    assert spec["xAxis"]["name"] == "Site local time"
    assert spec["xAxis"]["axisLabel"]["show"] is True
    assert spec["xAxis"]["axisLabel"]["interval"] == 0
    assert spec["xAxis"]["axisTick"]["interval"] == 0
    assert spec["xAxis"]["splitLine"]["show"] is True
    assert spec["xAxis"]["splitLine"]["interval"] == 0
    assert spec["xAxis"]["splitLine"]["lineStyle"]["type"] == "dotted"
    assert spec["xAxis"]["splitLine"]["lineStyle"]["width"] == 1
    assert spec["xAxis"]["splitLine"]["lineStyle"]["color"] == "#8c8c8c"
    assert spec["yAxis"]["name"] == "Forecast (%)"
    assert spec["yAxis"]["splitLine"]["lineStyle"]["type"] == "dotted"
    assert spec["dataset"]["source"]["target_time"].tolist() == [
        "2020-01-01 01:00:00",
        "2020-01-01 02:00:00",
    ]
    assert spec["dataset"]["source"]["hour"].tolist() == ["01:00", "02:00"]
    assert [series["name"] for series in spec["series"]] == ["cloud_cover"]
    assert [series["encode"]["x"] for series in spec["series"]] == ["hour"]
    download_calls = [value for name, value in st.calls if name == "download_button"]
    assert len(download_calls) == 3
    assert {call["file_name"] for call in download_calls} == {
        "forecast.csv",
        "forecast.json",
        "forecast.md",
    }
    captions = [value for name, value in st.calls if name == "caption"]
    assert any("2 site-local calendar day(s)" in value for value in captions)


def test_render_forecast_handles_empty_frame() -> None:
    site = make_site()
    st = _FakeStreamlit()
    render_forecast(
        st,
        {
            "version": "v1",
            "issue_time": None,
            "metadata": {"version": "v1"},
            "frame": pd.DataFrame(),
            "files": {},
        },
        site,
    )
    warnings = [value for name, value in st.calls if name == "warning"]
    assert "The forecast frame is empty." in warnings


def _streamlit_imports_at_module_top(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if "streamlit" in alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and "streamlit" in node.module:
            found.append(node.module)
    return found


def test_gui_modules_import_streamlit_lazily() -> None:
    src = Path(gui.__file__).resolve().parent
    assert _streamlit_imports_at_module_top(src / "gui.py") == []
    assert _streamlit_imports_at_module_top(src / "gui_app.py") == []
    # The app module can be imported without Streamlit installed.
    import cloudcast.gui_app as gui_app

    assert callable(gui_app.main)
