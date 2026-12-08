"""Laporan per event (Markdown + HTML) dan ringkasan katalog."""

from __future__ import annotations

import html
from pathlib import Path

from .pipeline import AnalysisResult


def _fmt(value: float | None, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}{suffix}"


def event_report_markdown(
    result: AnalysisResult, ground_truth: dict | None = None
) -> str:
    """Laporan Markdown satu event; bila ada ground truth, tampilkan error pick."""
    lines = [
        f"# Event {result.event_id} @ {result.station}",
        "",
        f"- Klasifikasi: **{result.classification}**",
        f"- Pick P: {_fmt(result.p_time_s, 3, ' dtk')}",
        f"- Pick S: {_fmt(result.s_time_s, 3, ' dtk')}",
        f"- S-P: {_fmt(result.sp_time_s, 3, ' dtk')}",
        f"- Jarak estimasi: {_fmt(result.distance_km, 1, ' km')}",
        f"- Magnitudo ML (edukasi): {_fmt(result.magnitude_ml, 2)}",
        f"- Amplitudo puncak horizontal: {_fmt(result.peak_amplitude_mm, 4, ' mm')}",
        f"- SNR: {_fmt(result.snr, 1)}",
        f"- Durasi sinyal: {_fmt(result.duration_s, 1, ' dtk')}",
        f"- Frekuensi dominan: {_fmt(result.dominant_frequency_hz, 2, ' Hz')}",
        f"- Rasio amplitudo S/P: {_fmt(result.sp_amplitude_ratio, 2)}",
        f"- STA/LTA maksimum: {_fmt(result.max_sta_lta, 1)}",
        f"- Jumlah trigger: {result.n_triggers}",
    ]
    if ground_truth and ground_truth.get("p_time_s") is not None:
        lines += ["", "## Perbandingan ground truth", ""]
        if result.p_time_s is not None:
            lines.append(
                f"- Error pick P: {result.p_time_s - ground_truth['p_time_s']:+.3f} dtk"
            )
        if result.s_time_s is not None and ground_truth.get("s_time_s") is not None:
            lines.append(
                f"- Error pick S: {result.s_time_s - ground_truth['s_time_s']:+.3f} dtk"
            )
        if result.distance_km is not None and ground_truth.get("distance_km"):
            lines.append(
                f"- Jarak benar: {ground_truth['distance_km']:.1f} km "
                f"(error {result.distance_km - ground_truth['distance_km']:+.1f} km)"
            )
        if result.magnitude_ml is not None and ground_truth.get("magnitude") is not None:
            lines.append(
                f"- ML benar: {ground_truth['magnitude']:.2f} "
                f"(error {result.magnitude_ml - ground_truth['magnitude']:+.2f})"
            )
    lines.append("")
    return "\n".join(lines)


def event_report_html(
    result: AnalysisResult, ground_truth: dict | None = None
) -> str:
    """Laporan HTML satu event (mandiri, tanpa aset eksternal)."""
    md = event_report_markdown(result, ground_truth)
    body_rows = []
    for line in md.splitlines():
        if line.startswith("# "):
            body_rows.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body_rows.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("- "):
            body_rows.append(f"<li>{html.escape(line[2:])}</li>")
    body = "\n".join(body_rows)
    return (
        "<!DOCTYPE html>\n<html lang=\"id\"><head><meta charset=\"utf-8\">"
        f"<title>Event {html.escape(result.event_id)}</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:720px;"
        "margin:2rem auto;padding:0 1rem;line-height:1.5}</style></head>"
        f"<body>{body}</body></html>\n"
    )


def catalog_summary_markdown(results: list[AnalysisResult], summary: dict) -> str:
    """Ringkasan katalog Markdown: tabel event + statistik."""
    lines = [
        "# Ringkasan katalog",
        "",
        f"- Total event: {summary['n_events']}",
        f"- Per kelas: {summary['counts_by_class']}",
        f"- Noise-like: {summary['n_noise_like']}",
        f"- Rentang ML: {_fmt(summary['magnitude_min'])} .. {_fmt(summary['magnitude_max'])}",
        f"- Rentang jarak: {_fmt(summary['distance_min_km'], 1, ' km')} .. "
        f"{_fmt(summary['distance_max_km'], 1, ' km')}",
        "",
        "| event | stasiun | kelas | P (dtk) | S (dtk) | jarak (km) | ML | SNR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.event_id} | {r.station} | {r.classification} | "
            f"{_fmt(r.p_time_s, 2)} | {_fmt(r.s_time_s, 2)} | "
            f"{_fmt(r.distance_km, 1)} | {_fmt(r.magnitude_ml)} | {_fmt(r.snr, 1)} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_event_reports(
    result: AnalysisResult, out_dir: str | Path, ground_truth: dict | None = None
) -> tuple[Path, Path]:
    """Tulis laporan .md dan .html satu event; kembalikan kedua path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{result.event_id}.md"
    html_path = out_dir / f"{result.event_id}.html"
    md_path.write_text(event_report_markdown(result, ground_truth), encoding="utf-8")
    html_path.write_text(event_report_html(result, ground_truth), encoding="utf-8")
    return md_path, html_path
