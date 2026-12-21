"""Local Streamlit entry point for package-driven inference (TASKS.md T8.5).

Run (human only, AGENTS.md rule 11)::

    pip install -e ".[gui]"
    python -m streamlit run src/cloudcast/gui_app.py

The app imports Streamlit lazily so the rest of the package and the default
test suite keep working without the optional ``gui`` extra. It calls the
existing ``run_prediction`` path only; it never trains, fine-tunes, exports or
changes ``latest.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def render_forecast(st: Any, payload: dict[str, Any], site: Any) -> None:
    """Render one prediction payload in a Streamlit-like module ``st``."""
    from cloudcast.gui import (
        format_site_timestamp,
        group_forecast_by_local_day,
        issue_time_lag_warning,
        site_timezone_label,
    )

    metadata = payload.get("metadata") or {}
    version = payload.get("version") or metadata.get("version")
    issue_time = payload.get("issue_time") or metadata.get("issue_time")
    st.subheader("Forecast")
    if issue_time:
        st.write(
            f"Issue time ({site_timezone_label(site)}): {format_site_timestamp(issue_time, site)}"
        )
    st.caption(
        f"Version {version} · model {metadata.get('model')} · kind {metadata.get('kind')} · "
        f"source {metadata.get('source')} · backend {metadata.get('backend')}"
    )
    if issue_time:
        lag_message = issue_time_lag_warning(issue_time, site)
        if lag_message:
            st.warning(lag_message)
    for warning in payload.get("warnings") or []:
        st.warning(str(warning))

    files = payload.get("files") or {}
    downloads = (
        ("csv", "forecast.csv", "text/csv"),
        ("json", "forecast.json", "application/json"),
        ("markdown", "forecast.md", "text/markdown"),
    )
    available = [
        (key, label, mime, Path(files[key]))
        for key, label, mime in downloads
        if key in files and Path(files[key]).is_file()
    ]
    if available:
        columns = st.columns(len(available))
        for column, (key, label, mime, path) in zip(columns, available, strict=True):
            with column:
                st.download_button(
                    label=f"Download {label}",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime=mime,
                    key=f"download-{key}-{payload.get('site_id')}-{version}",
                )
        st.caption("Downloaded output files keep timestamps in UTC; display uses site-local time.")

    frame = payload.get("frame")
    if frame is None or len(frame) == 0:
        st.warning("The forecast frame is empty.")
        return
    days = group_forecast_by_local_day(frame, site)
    if not days:
        st.warning("No forecast rows could be grouped by site-local day.")
        return
    st.caption(
        f"Showing {len(days)} site-local calendar day(s); each day has its own table and graph. "
        "All timestamps below use the site timezone."
    )
    for day in days:
        st.subheader(day.label)
        st.dataframe(
            day.table,
            hide_index=True,
            width="stretch",
            alt=f"Forecast table for {day.label} in site local time",
        )
        st.line_chart(
            day.chart,
            width="stretch",
            x_label="Site local time",
            y_label="Forecast (%)",
            alt=f"Forecast values by site local time for {day.label}",
        )


def main() -> None:
    """Streamlit app entry point."""
    import streamlit as st

    from cloudcast.gui import (
        available_models,
        format_horizons,
        horizon_support_message,
        list_site_ids,
        model_horizons,
        model_option_map,
        site_timezone_label,
    )
    from cloudcast.inference import run_prediction
    from cloudcast.utils.config import load_site, project_root

    root = project_root()
    st.set_page_config(page_title="cloudcast forecast", layout="wide")
    st.title("cloudcast — local cloud-cover forecast")
    st.caption(
        "Package-driven inference only: this app never trains, fine-tunes or modifies a bundle. "
        "It refreshes the newest available historical data before predicting."
    )

    site_ids = list_site_ids(root)
    if not site_ids:
        st.error("No site configs found under `configs/sites/`.")
        return
    site_id = st.selectbox("Site", site_ids, key="site")
    try:
        site = load_site(site_id, root)
    except Exception as exc:
        st.error(f"Cannot load site config for {site_id!r}: {exc}")
        return
    st.caption(f"All displayed timestamps use the site timezone: {site_timezone_label(site)}")

    rows = available_models(site_id, root)
    if not rows:
        st.info(
            f"No exported model versions for site {site_id!r}. Run `train` and `export` first; "
            "no `promote` is needed to use a version here."
        )
        return
    horizons_by_version = {
        str(row["version"]): model_horizons(site_id, str(row["version"]), root)
        for row in rows
        if row.get("version")
    }
    options = model_option_map(rows, horizons_by_version)
    if not options:
        st.error("Exported model directories were found, but none has a readable version id.")
        return
    labels = list(options)
    active_version = next((row.get("version") for row in rows if row.get("active")), None)
    active_label = next(
        (label for label, value in options.items() if value == active_version),
        labels[0],
    )
    selected_label = st.selectbox(
        "Exported model version",
        labels,
        index=labels.index(active_label),
        key="model",
    )
    version = options[selected_label]
    selected_row = next(row for row in rows if row.get("version") == version)
    if selected_row.get("error"):
        st.warning(f"Selected package reports an error: {selected_row['error']}")

    horizons = horizons_by_version.get(version)
    st.write(f"Available horizons: {format_horizons(horizons)}")
    support_message = horizon_support_message(horizons)
    if support_message:
        st.warning(support_message)
    else:
        st.success("This bundle covers the full 7-day (168 h) horizon.")

    cache_key = f"{site_id}:{version}"
    run_clicked = st.button(
        "Refresh latest data and forecast",
        type="primary",
        key="run-forecast",
    )
    if run_clicked:
        with st.spinner("Fetching latest data and running the forecast..."):
            try:
                payload = run_prediction(
                    site_id,
                    model=version,
                    root=root,
                    refresh=True,
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return
        st.session_state["forecast_payload"] = {"key": cache_key, "payload": payload}

    stored = st.session_state.get("forecast_payload")
    if stored and stored.get("key") == cache_key:
        render_forecast(st, stored["payload"], site)
    elif not run_clicked:
        st.info(
            "Click the button to refresh the newest available historical data and generate "
            "a forecast for the selected bundle."
        )


if __name__ == "__main__":  # pragma: no cover - human-run Streamlit entry
    main()
