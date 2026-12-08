"""Jalankan tiga skenario contoh + batch multi-event, tulis RESULTS.md.

Semua angka di RESULTS.md berasal dari run ini (bukan dikarang):
error picking P/S terhadap ground truth generator, jarak estimasi vs
benar, dan ML estimasi vs benar.

Pakai: python examples/run_examples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seismic_analyzer.catalog import analyze_directory, catalog_rows, summarize_catalog  # noqa: E402
from seismic_analyzer.generator import EventSpec, generate_event  # noqa: E402
from seismic_analyzer.io import save_waveform, write_catalog_csv, write_catalog_json  # noqa: E402
from seismic_analyzer.pipeline import analyze_waveform  # noqa: E402
from seismic_analyzer.plotting import plot_waveform  # noqa: E402
from seismic_analyzer.report import catalog_summary_markdown, write_event_reports  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
SCENARIOS = ["local-clean", "regional-far", "noise-glitch"]

# Batch tambahan: beberapa event/stasiun untuk katalog.
BATCH_SPECS = [
    EventSpec("batch-local-25km", distance_km=25, magnitude=2.5, duration_s=150, seed=7, station="STA01"),
    EventSpec("batch-local-80km", distance_km=80, magnitude=3.8, duration_s=180, seed=8, station="STA02"),
    EventSpec("batch-regional-200km", distance_km=200, magnitude=4.6, duration_s=180, seed=9, station="STA03"),
    EventSpec("batch-regional-600km", distance_km=600, magnitude=5.8, duration_s=300, seed=99, station="STA02"),
    EventSpec("batch-noise", distance_km=0, magnitude=0, kind="noise", duration_s=120, seed=55, station="STA03"),
]


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def main() -> int:
    wave_dir = OUT / "waveforms"
    report_dir = OUT / "reports"
    wave_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in SCENARIOS:
        payload = json.loads((HERE / "scenarios" / f"{name}.json").read_text(encoding="utf-8"))
        spec = EventSpec(**payload["events"][0])
        waveform = generate_event(spec)
        save_waveform(waveform, wave_dir / f"{spec.event_id}.npz")
        result = analyze_waveform(waveform)
        write_event_reports(result, report_dir, waveform.ground_truth)
        plot_waveform(waveform, report_dir / f"{spec.event_id}.png",
                      result.p_time_s, result.s_time_s)
        gt = waveform.ground_truth
        p_err = None if result.p_time_s is None or gt["p_time_s"] is None else result.p_time_s - gt["p_time_s"]
        s_err = None if result.s_time_s is None or gt["s_time_s"] is None else result.s_time_s - gt["s_time_s"]
        rows.append((spec, result, gt, p_err, s_err))
        print(f"{spec.event_id}: {result.classification}, P err {fmt(p_err)}, S err {fmt(s_err)}")

    for spec in BATCH_SPECS:
        waveform = generate_event(spec)
        save_waveform(waveform, wave_dir / f"{spec.event_id}.npz")

    results = analyze_directory(wave_dir)
    write_catalog_csv(catalog_rows(results), OUT / "catalog.csv")
    write_catalog_json(catalog_rows(results), OUT / "catalog.json")
    summary = summarize_catalog(results)
    (OUT / "catalog-summary.md").write_text(
        catalog_summary_markdown(results, summary), encoding="utf-8"
    )
    print(f"batch: {summary['n_events']} events {summary['counts_by_class']}")

    lines = [
        "# Hasil contoh (run nyata)",
        "",
        "Angka di bawah dihasilkan `examples/run_examples.py` dari run beneran;",
        "ground truth berasal dari generator (seed tetap per skenario).",
        "",
        "## Tiga skenario utama",
        "",
        "| skenario | kelas | error P (dtk) | error S (dtk) | jarak est/benar (km) | ML est/benar | SNR | durasi (dtk) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for spec, result, gt, p_err, s_err in rows:
        dist = "-" if result.distance_km is None else f"{result.distance_km:.1f}/{gt['distance_km']:.0f}"
        mag = "-" if result.magnitude_ml is None else f"{result.magnitude_ml:.2f}/{gt['magnitude']:.1f}"
        lines.append(
            f"| {spec.event_id} | {result.classification} | {fmt(p_err)} | {fmt(s_err)} "
            f"| {dist} | {mag} | {result.snr:.1f} | {result.duration_s:.1f} |"
        )
    lines += [
        "",
        "## Katalog batch (8 waveform)",
        "",
        f"- Total event: {summary['n_events']}",
        f"- Per kelas: {summary['counts_by_class']}",
        f"- Rentang ML estimasi: {fmt(summary['magnitude_min'], 2)} .. {fmt(summary['magnitude_max'], 2)}",
        f"- Rentang jarak estimasi: {fmt(summary['distance_min_km'], 1)} .. {fmt(summary['distance_max_km'], 1)} km",
        "",
        "| event | stasiun | kelas | jarak (km) | ML |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.event_id} | {r.station} | {r.classification} | "
            f"{fmt(r.distance_km, 1)} | {fmt(r.magnitude_ml, 2)} |"
        )
    lines += [
        "",
        "Output lengkap: `examples/output/catalog.csv`, `catalog.json`,",
        "`catalog-summary.md`, laporan per event + plot di `examples/output/reports/`.",
        "",
    ]
    (HERE / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"RESULTS.md written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
