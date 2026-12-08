"""CLI seismic-waveform-analyzer.

Subcommands:
    generate  buat waveform sintetik dari skenario JSON
    analyze   analisis satu file waveform NPZ
    batch     analisis direktori waveform -> katalog CSV/JSON
    report    buat laporan Markdown/HTML + plot dari katalog/waveform
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import analyze_directory, catalog_rows, summarize_catalog
from .generator import EventSpec, generate_event
from .io import load_waveform, save_waveform, write_catalog_csv, write_catalog_json
from .pipeline import analyze_waveform
from .plotting import plot_waveform
from .report import catalog_summary_markdown, write_event_reports


def _load_scenario(path: Path) -> list[EventSpec]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    events = payload["events"] if isinstance(payload, dict) else payload
    return [EventSpec(**event) for event in events]


def cmd_generate(args: argparse.Namespace) -> int:
    specs = _load_scenario(Path(args.scenario))
    out_dir = Path(args.out)
    for spec in specs:
        waveform = generate_event(spec)
        path = save_waveform(waveform, out_dir / f"{spec.event_id}.npz")
        print(f"generated {path} (seed={spec.seed})")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    waveform = load_waveform(Path(args.waveform))
    result = analyze_waveform(waveform)
    print(json.dumps(result.to_dict(), indent=2))
    if args.out:
        out_dir = Path(args.out)
        write_event_reports(result, out_dir, waveform.ground_truth)
        plot_waveform(
            waveform,
            out_dir / f"{result.event_id}.png",
            result.p_time_s,
            result.s_time_s,
        )
        print(f"reports written to {out_dir}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    results = analyze_directory(Path(args.directory))
    rows = catalog_rows(results)
    out_dir = Path(args.out)
    csv_path = write_catalog_csv(rows, out_dir / "catalog.csv")
    json_path = write_catalog_json(rows, out_dir / "catalog.json")
    summary = summarize_catalog(results)
    print(f"analyzed {summary['n_events']} events: {summary['counts_by_class']}")
    print(f"catalog: {csv_path}, {json_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    waveform_dir = Path(args.directory)
    out_dir = Path(args.out)
    results = []
    for path in sorted(waveform_dir.glob("*.npz")):
        waveform = load_waveform(path)
        result = analyze_waveform(waveform)
        results.append(result)
        write_event_reports(result, out_dir, waveform.ground_truth)
        plot_waveform(
            waveform, out_dir / f"{result.event_id}.png",
            result.p_time_s, result.s_time_s,
        )
    summary = summarize_catalog(results)
    summary_path = out_dir / "catalog-summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(catalog_summary_markdown(results, summary), encoding="utf-8")
    print(f"reports for {len(results)} events written to {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seismic-analyzer",
        description="Deteksi fase seismik: generator sintetik, STA/LTA + AIC picker, "
        "jarak S-P, magnitudo lokal edukasi, katalog & laporan.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="buat waveform sintetik dari skenario JSON")
    p_gen.add_argument("scenario", help="path file skenario JSON")
    p_gen.add_argument("--out", required=True, help="direktori output waveform NPZ")
    p_gen.set_defaults(func=cmd_generate)

    p_an = sub.add_parser("analyze", help="analisis satu waveform NPZ")
    p_an.add_argument("waveform", help="path file waveform NPZ")
    p_an.add_argument("--out", default=None, help="direktori laporan + plot (opsional)")
    p_an.set_defaults(func=cmd_analyze)

    p_batch = sub.add_parser("batch", help="analisis direktori waveform ke katalog")
    p_batch.add_argument("directory", help="direktori berisi file *.npz")
    p_batch.add_argument("--out", required=True, help="direktori output katalog")
    p_batch.set_defaults(func=cmd_batch)

    p_rep = sub.add_parser("report", help="laporan per event + ringkasan katalog")
    p_rep.add_argument("directory", help="direktori berisi file *.npz")
    p_rep.add_argument("--out", required=True, help="direktori output laporan")
    p_rep.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
