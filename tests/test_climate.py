"""External climate indices: parsing, causal merge and interim cleaning (T7.4)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cloudcast.data.climate import (
    CLIMATE_FEATURE_COLUMNS,
    CLIMATE_USER_AGENT,
    ClimateError,
    _default_fetcher,
    build_climate_features,
    clean_climate,
    download_climate,
    load_climate_records,
    maybe_site_climate_features,
    parse_mjo_rmm,
    parse_oni,
)
from cloudcast.features.lags import build_issue_features
from cloudcast.features.windows import build_sequence_channels
from cloudcast.utils.config import ConfigError, load_climate
from tests.helpers import make_features_config, make_site, synthetic_hourly_table, write_yaml

ONI_TEXT = """\
SEAS YR TOTAL ANOM
DJF 2023 27.10 1.80
JFM 2023 27.00 1.50
NDJ 2023 28.00 2.00
not a row
"""

MJO_TEXT = """\
# BoM RMM sample
2024 1 1 1.0 0.0 5 1.0
2024 1 2 0.0 1.0 6 1.0
2024 1 3 0.5 -0.5 7
"""


def _write_climate_config(repo: Path, **overrides) -> None:
    raw = {
        "enabled": True,
        "max_age_days": None,
        "sources": {
            "oni": {
                "format": "oni",
                "url": "https://example.test/oni.txt",
                "release_lag_days": 45,
                "filename": "oni.raw.txt",
            },
            "mjo": {
                "format": "bom",
                "url": "https://example.test/mjo.txt",
                "release_lag_days": 1,
                "filename": "mjo_rmm.raw.txt",
            },
        },
        "paths": {
            "raw": "data/{site_id}/raw/climate",
            "interim": "data/{site_id}/interim",
            "output_file": "climate_indices.parquet",
        },
    }
    raw.update(overrides)
    write_yaml(repo / "configs" / "climate.yaml", raw)


def _put_raw_climate(repo: Path) -> Path:
    raw_dir = repo / "data" / "test_site" / "raw" / "climate"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "oni.raw.txt").write_text(ONI_TEXT, encoding="utf-8")
    (raw_dir / "mjo_rmm.raw.txt").write_text(MJO_TEXT, encoding="utf-8")
    return raw_dir


def test_shipped_climate_config_loads() -> None:
    from cloudcast.utils.config import project_root

    config = load_climate(project_root())
    assert config.enabled is True
    assert config.max_age_days is None
    assert set(config.sources) == {"oni", "mjo"}
    assert config.sources["oni"].format == "oni"
    assert config.sources["oni"].release_lag_days == 45
    assert config.sources["mjo"].format == "bom"
    assert config.sources["mjo"].release_lag_days == 1
    assert config.sources["mjo"].url == (
        "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt"
    )


def test_climate_config_rejects_bad_values(repo: Path) -> None:
    _write_climate_config(repo, sources={"oni": {"format": "unknown", "url": "x"}})
    with pytest.raises(ConfigError, match="format must be oni or bom"):
        load_climate(repo)
    _write_climate_config(repo, sources={})
    with pytest.raises(ConfigError, match="sources must be a non-empty mapping"):
        load_climate(repo)
    _write_climate_config(
        repo,
        sources={"oni": {"format": "oni", "url": "x", "release_lag_days": -1}},
    )
    with pytest.raises(ConfigError, match="release_lag_days"):
        load_climate(repo)
    _write_climate_config(repo, max_age_days=0)
    with pytest.raises(ConfigError, match="max_age_days"):
        load_climate(repo)


def test_parse_oni_sets_middle_month_and_conservative_release_time() -> None:
    frame = parse_oni(ONI_TEXT, release_lag_days=45)
    assert len(frame) == 3
    assert list(frame.columns) == ["valid_time", "available_from", "enso_oni", "enso_oni_anom"]
    djf = frame.loc[frame["enso_oni"] == 27.1].iloc[0]
    assert djf["valid_time"] == pd.Timestamp("2023-01-01", tz="UTC")
    # End of Feb 2023 + 1 day + 45-day conservative release lag.
    assert djf["available_from"] == pd.Timestamp("2023-04-15", tz="UTC")
    ndj = frame.loc[frame["enso_oni"] == 28.0].iloc[0]
    assert ndj["valid_time"] == pd.Timestamp("2023-12-01", tz="UTC")
    assert ndj["available_from"] == pd.Timestamp("2024-02-15", tz="UTC")
    assert frame.attrs["source"] == "oni"

    immediate = parse_oni("DJF 2023 27.1 1.8\n", release_lag_days=0)
    assert immediate["available_from"].iloc[0] == pd.Timestamp("2023-03-01", tz="UTC")
    with pytest.raises(ClimateError, match="release_lag_days"):
        parse_oni(ONI_TEXT, release_lag_days=-1)
    with pytest.raises(ClimateError, match="no ONI records"):
        parse_oni("SEAS YR TOTAL ANOM\n")


def test_parse_mjo_rmm_derives_amplitude_phase_and_release() -> None:
    frame = parse_mjo_rmm(MJO_TEXT, release_lag_days=1)
    assert len(frame) == 3
    first = frame.iloc[0]
    assert first["valid_time"] == pd.Timestamp("2024-01-01", tz="UTC")
    assert first["available_from"] == pd.Timestamp("2024-01-02", tz="UTC")
    assert first["mjo_rmm1"] == 1.0
    assert first["mjo_rmm2"] == 0.0
    assert first["mjo_amplitude"] == 1.0
    assert first["mjo_phase_sin"] == pytest.approx(0.0)
    assert first["mjo_phase_cos"] == pytest.approx(1.0)
    second = frame.iloc[1]
    assert second["mjo_phase_sin"] == pytest.approx(1.0)
    assert second["mjo_phase_cos"] == pytest.approx(0.0, abs=1e-12)
    third = frame.iloc[2]
    assert third["mjo_amplitude"] == pytest.approx(np.hypot(0.5, -0.5))
    assert frame.attrs["source"] == "mjo"
    with pytest.raises(ClimateError, match="release_lag_days"):
        parse_mjo_rmm(MJO_TEXT, release_lag_days=-1)
    with pytest.raises(ClimateError, match="no MJO RMM records"):
        parse_mjo_rmm("# no data\n")


def test_parse_mjo_rmm_skips_missing_value_rows() -> None:
    text = (
        "# header\n"
        "2026 12 15 0.7 -2.6 3 2.76\n"
        "2026 12 16 9.99999962E+35 9.99999962E+35 999 9.99999962E+35 Missing_value\n"
        "2026 12 17 1.0 2.0 4 2.23\n"
    )
    frame = parse_mjo_rmm(text)
    assert list(frame["valid_time"]) == [
        pd.Timestamp("2026-12-15", tz="UTC"),
        pd.Timestamp("2026-12-17", tz="UTC"),
    ]
    assert frame["mjo_rmm1"].tolist() == pytest.approx([0.7, 1.0])


def test_default_climate_fetcher_sends_user_agent(monkeypatch) -> None:
    calls: list[dict] = []

    class Response:
        text = "200 OK"

        def raise_for_status(self) -> None:
            return None

    def fake_get(url: str, *, timeout: int, headers: dict) -> Response:
        calls.append({"url": url, "timeout": timeout, "headers": headers})
        return Response()

    monkeypatch.setattr("requests.get", fake_get)
    assert _default_fetcher("https://example.test/climate.txt", retries=0, backoff_factor=0) == (
        "200 OK"
    )
    assert calls == [
        {
            "url": "https://example.test/climate.txt",
            "timeout": 60,
            "headers": {"User-Agent": CLIMATE_USER_AGENT},
        }
    ]


def test_build_climate_features_only_uses_released_records() -> None:
    oni = parse_oni(ONI_TEXT, release_lag_days=45)
    mjo = parse_mjo_rmm(MJO_TEXT, release_lag_days=1)
    records = pd.concat(
        [oni.assign(source="oni"), mjo.assign(source="mjo")],
        ignore_index=True,
        sort=False,
    ).reindex(columns=["source", "valid_time", "available_from", *CLIMATE_FEATURE_COLUMNS])
    index = pd.DatetimeIndex(
        [
            "2023-04-14T23:00:00+00:00",  # one hour before the DJF record is released
            "2023-04-15T00:00:00+00:00",  # exactly at release
            "2024-01-02T00:00:00+00:00",  # MJO 2024-01-01 released
        ],
        name="time_utc",
    )
    features = build_climate_features(index, records)
    assert list(features.columns) == list(CLIMATE_FEATURE_COLUMNS)
    assert np.isnan(features.loc[index[0], "enso_oni"])
    assert features.loc[index[1], "enso_oni"] == pytest.approx(27.1)
    # JFM released 2023-05-16; at 2023-04-15 the latest released ONI is DJF.
    assert features.loc[index[1], "enso_oni_anom"] == pytest.approx(1.8)
    # The 2024-01-02 record (valid 2024-01-01) is available from 2024-01-02.
    assert features.loc[index[2], "mjo_rmm1"] == pytest.approx(1.0)
    # NDJ 2023 is only released 2024-02-15, so the latest released ONI is JFM 2023.
    assert features.loc[index[2], "enso_oni"] == pytest.approx(27.0)

    # Future values never leak into earlier timestamps.
    changed = records.copy()
    changed.loc[changed["source"] == "oni", "enso_oni"] = 999.0
    changed_features = build_climate_features(index, changed)
    assert changed_features.loc[index[0], "enso_oni"] != changed_features.loc[index[0], "enso_oni"]
    assert changed_features.loc[index[1], "enso_oni"] == pytest.approx(999.0)

    # max_age_days blanks stale indices at issue time.
    stale = build_climate_features(index, records, max_age_days=10)
    assert np.isnan(stale.loc[index[2], "enso_oni"])
    assert stale.loc[index[2], "mjo_rmm1"] == pytest.approx(1.0)

    empty = build_climate_features(index, None)
    assert empty.shape == (3, len(CLIMATE_FEATURE_COLUMNS))
    assert empty.isna().all().all()


def test_download_and_clean_climate_with_fake_fetcher(repo: Path) -> None:
    _write_climate_config(repo)
    calls: list[str] = []

    def fake_fetcher(url: str) -> str:
        calls.append(url)
        return ONI_TEXT if url.endswith("oni.txt") else MJO_TEXT

    written = download_climate("test_site", repo, fetcher=fake_fetcher)
    assert len(written) == 2
    assert len(calls) == 2
    raw_dir = repo / "data" / "test_site" / "raw" / "climate"
    assert (raw_dir / "oni.raw.txt").read_text(encoding="utf-8") == ONI_TEXT
    # Second call is a no-op: raw files are immutable and existing files skipped.
    assert download_climate("test_site", repo, fetcher=fake_fetcher) == []
    assert len(calls) == 2

    records, report, path = clean_climate("test_site", repo)
    assert path.is_file()
    assert report["rows"] == 6
    assert report["sources"] == {"oni": 3, "mjo": 3}
    assert report["feature_names"] == list(CLIMATE_FEATURE_COLUMNS)
    assert set(records["source"]) == {"oni", "mjo"}
    loaded = load_climate_records("test_site", repo)
    assert len(loaded) == 6

    features = maybe_site_climate_features("test_site", loaded["valid_time"], repo)
    assert features is not None
    assert list(features.columns) == list(CLIMATE_FEATURE_COLUMNS)


def test_clean_climate_reports_missing_files_and_unknown_source(repo: Path) -> None:
    _write_climate_config(repo)
    with pytest.raises(ClimateError, match="no raw climate files"):
        clean_climate("test_site", repo)
    with pytest.raises(ConfigError, match="unknown climate source"):
        download_climate("test_site", repo, fetcher=lambda url: "", sources=("bogus",))


def test_maybe_site_climate_features_skips_missing_or_disabled(repo: Path) -> None:
    index = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    assert maybe_site_climate_features("test_site", index, repo) is None
    _write_climate_config(repo)
    assert maybe_site_climate_features("test_site", index, repo) is None
    _put_raw_climate(repo)
    clean_climate("test_site", repo)
    _write_climate_config(repo, enabled=False)
    assert maybe_site_climate_features("test_site", index, repo) is None


def test_climate_columns_wire_into_issue_and_sequence_builders() -> None:
    table = synthetic_hourly_table()
    config = make_features_config()
    site = make_site()
    climate = pd.DataFrame(
        {"oni_anom": np.linspace(-1.0, 1.0, len(table)), "mjo_rmm1": 0.5},
        index=table.index,
    )

    issue, groups = build_issue_features(table, config, site, climate_features=climate)
    assert {"oni_anom", "mjo_rmm1"} <= set(issue.columns)
    assert groups["oni_anom"] == "climate"
    assert groups["mjo_rmm1"] == "climate"
    assert issue["oni_anom"].dtype == np.float32

    disabled_issue, disabled_groups = build_issue_features(
        table, config, site, feature_groups={"climate": False}, climate_features=climate
    )
    assert "oni_anom" not in disabled_issue.columns
    assert "climate" not in disabled_groups.values()

    channels, channel_groups = build_sequence_channels(
        table, config, site, climate_features=climate
    )
    assert {"oni_anom", "mjo_rmm1"} <= set(channels.columns)
    assert channel_groups["oni_anom"] == "climate"
    assert channel_groups["mjo_rmm1"] == "climate"


def test_download_climate_refresh_writes_immutable_snapshots_and_dedupes(repo: Path) -> None:
    _write_climate_config(repo)
    raw_dir = _put_raw_climate(repo)
    original_oni = (raw_dir / "oni.raw.txt").read_text(encoding="utf-8")
    changed = ONI_TEXT.replace("27.10 1.80", "27.50 2.20")
    changed_again = changed.replace("27.50 2.20", "27.90 2.60")

    def fetcher_for(oni_text: str):
        return lambda url: oni_text if url.endswith("oni.txt") else MJO_TEXT

    written = download_climate(
        "test_site",
        repo,
        fetcher=fetcher_for(changed),
        refresh=True,
        now=datetime(2026, 12, 21, tzinfo=UTC),
    )
    assert len(written) == 1
    assert (raw_dir / "oni.raw.txt").read_text(encoding="utf-8") == original_oni
    snapshot = written[0]
    assert snapshot != raw_dir / "oni.raw.txt"
    assert snapshot.name.startswith("oni.raw.") and snapshot.suffix == ".txt"
    assert snapshot.read_text(encoding="utf-8") == changed

    # Unchanged remote content writes no snapshot.
    assert (
        download_climate(
            "test_site",
            repo,
            fetcher=fetcher_for(changed),
            refresh=True,
            now=datetime(2026, 12, 22, tzinfo=UTC),
        )
        == []
    )

    second = download_climate(
        "test_site",
        repo,
        fetcher=fetcher_for(changed_again),
        refresh=True,
        now=datetime(2026, 12, 23, tzinfo=UTC),
    )
    assert len(second) == 1
    assert second[0] != snapshot

    records, report, _ = clean_climate("test_site", repo)
    assert report["rows"] == 6  # deduplicated by (source, valid_time), keep last
    oni = records[records["source"] == "oni"].set_index("valid_time")
    assert oni.loc[pd.Timestamp("2023-01-01", tz="UTC"), "enso_oni"] == pytest.approx(27.90)
