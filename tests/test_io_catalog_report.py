"""Tes IO, katalog batch, laporan, dan plot."""

import json

import numpy as np
import pytest

from seismic_analyzer.catalog import analyze_directory, catalog_rows, summarize_catalog
from seismic_analyzer.io import (
    load_waveform,
    read_catalog_csv,
    save_waveform,
    write_catalog_csv,
    write_catalog_json,
)
from seismic_analyzer.pipeline import analyze_waveform
from seismic_analyzer.plotting import plot_sta_lta, plot_waveform
from seismic_analyzer.report import (
    catalog_summary_markdown,
    event_report_html,
    event_report_markdown,
    write_event_reports,
)


def test_waveform_roundtrip(local_event, tmp_path):
    path = save_waveform(local_event, tmp_path / "evt.npz")
    loaded = load_waveform(path)
    assert loaded.event_id == local_event.event_id
    assert loaded.station == local_event.station
    assert loaded.sampling_rate_hz == local_event.sampling_rate_hz
    for comp in ("Z", "N", "E"):
        assert np.allclose(loaded.data[comp], local_event.data[comp])
    assert loaded.ground_truth["p_time_s"] == pytest.approx(
        local_event.ground_truth["p_time_s"]
    )


def test_catalog_csv_roundtrip(local_event, tmp_path):
    rows = [analyze_waveform(local_event).to_dict()]
    path = write_catalog_csv(rows, tmp_path / "catalog.csv")
    loaded = read_catalog_csv(path)
    assert len(loaded) == 1
    assert loaded[0]["event_id"] == local_event.event_id
    assert loaded[0]["classification"] == "local"


def test_catalog_json_written(local_event, tmp_path):
    rows = [analyze_waveform(local_event).to_dict()]
    path = write_catalog_json(rows, tmp_path / "catalog.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload[0]["event_id"] == local_event.event_id
    assert payload[0]["magnitude_ml"] == pytest.approx(3.2, abs=0.3)


def test_analyze_directory_batch(local_event, regional_event, noise_event, tmp_path):
    for wf in (local_event, regional_event, noise_event):
        save_waveform(wf, tmp_path / f"{wf.event_id}.npz")
    results = analyze_directory(tmp_path)
    assert len(results) == 3
    by_id = {r.event_id: r for r in results}
    assert by_id["evt-local"].classification == "local"
    assert by_id["evt-regional"].classification == "regional"
    assert by_id["evt-noise"].classification in ("noise", "glitch")


def test_summarize_catalog(local_event, regional_event, noise_event):
    results = [analyze_waveform(wf) for wf in (local_event, regional_event, noise_event)]
    summary = summarize_catalog(results)
    assert summary["n_events"] == 3
    assert summary["counts_by_class"]["local"] == 1
    assert summary["counts_by_class"]["regional"] == 1
    assert summary["n_noise_like"] == 1
    assert summary["magnitude_max"] == pytest.approx(5.0, abs=0.3)
    assert summary["distance_min_km"] == pytest.approx(40.0, abs=3.0)


def test_catalog_rows_match_results(local_event):
    result = analyze_waveform(local_event)
    rows = catalog_rows([result])
    assert rows[0]["event_id"] == result.event_id


def test_event_report_markdown_content(local_event):
    result = analyze_waveform(local_event)
    md = event_report_markdown(result, local_event.ground_truth)
    assert "evt-local" in md
    assert "local" in md
    assert "Error pick P" in md
    assert "ML benar: 3.20" in md


def test_event_report_html_content(local_event):
    result = analyze_waveform(local_event)
    html_text = event_report_html(result, local_event.ground_truth)
    assert html_text.startswith("<!DOCTYPE html>")
    assert "evt-local" in html_text


def test_write_event_reports_files(local_event, tmp_path):
    result = analyze_waveform(local_event)
    md_path, html_path = write_event_reports(result, tmp_path, local_event.ground_truth)
    assert md_path.exists() and html_path.exists()
    assert "evt-local" in md_path.read_text(encoding="utf-8")


def test_catalog_summary_markdown(local_event):
    results = [analyze_waveform(local_event)]
    summary = summarize_catalog(results)
    md = catalog_summary_markdown(results, summary)
    assert "Total event: 1" in md
    assert "| evt-local |" in md


def test_plot_waveform_creates_png(local_event, tmp_path):
    result = analyze_waveform(local_event)
    path = plot_waveform(
        local_event, tmp_path / "evt.png", result.p_time_s, result.s_time_s
    )
    assert path.exists()
    assert path.stat().st_size > 5000


def test_plot_sta_lta_creates_png(tmp_path):
    cf = np.linspace(0, 5, 1000)
    path = plot_sta_lta(cf, 100.0, tmp_path / "cf.png")
    assert path.exists()
    assert path.stat().st_size > 1000
