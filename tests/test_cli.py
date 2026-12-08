"""Tes smoke CLI: generate -> analyze -> batch -> report."""

import json

import pytest

from seismic_analyzer.cli import build_parser, main


@pytest.fixture
def scenario_file(tmp_path):
    scenario = {
        "events": [
            {
                "event_id": "cli-local",
                "distance_km": 40,
                "magnitude": 3.2,
                "duration_s": 120,
                "seed": 11,
            },
            {
                "event_id": "cli-noise",
                "distance_km": 0,
                "magnitude": 0,
                "kind": "noise",
                "duration_s": 120,
                "seed": 33,
                "spike_count": 2,
            },
        ]
    }
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    return path


def test_parser_has_subcommands():
    parser = build_parser()
    help_text = parser.format_help()
    for name in ("generate", "analyze", "batch", "report"):
        assert name in help_text


def test_cli_generate_and_analyze(scenario_file, tmp_path, capsys):
    wave_dir = tmp_path / "waves"
    assert main(["generate", str(scenario_file), "--out", str(wave_dir)]) == 0
    assert (wave_dir / "cli-local.npz").exists()
    assert (wave_dir / "cli-noise.npz").exists()

    capsys.readouterr()
    assert main(["analyze", str(wave_dir / "cli-local.npz")]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["classification"] == "local"
    assert payload["distance_km"] == pytest.approx(40.0, abs=3.0)


def test_cli_analyze_with_reports(scenario_file, tmp_path):
    wave_dir = tmp_path / "waves"
    main(["generate", str(scenario_file), "--out", str(wave_dir)])
    out_dir = tmp_path / "reports"
    assert main(["analyze", str(wave_dir / "cli-local.npz"), "--out", str(out_dir)]) == 0
    assert (out_dir / "cli-local.md").exists()
    assert (out_dir / "cli-local.html").exists()
    assert (out_dir / "cli-local.png").exists()


def test_cli_batch(scenario_file, tmp_path):
    wave_dir = tmp_path / "waves"
    main(["generate", str(scenario_file), "--out", str(wave_dir)])
    out_dir = tmp_path / "catalog"
    assert main(["batch", str(wave_dir), "--out", str(out_dir)]) == 0
    rows = json.loads((out_dir / "catalog.json").read_text(encoding="utf-8"))
    assert len(rows) == 2
    assert (out_dir / "catalog.csv").exists()


def test_cli_report(scenario_file, tmp_path):
    wave_dir = tmp_path / "waves"
    main(["generate", str(scenario_file), "--out", str(wave_dir)])
    out_dir = tmp_path / "reports"
    assert main(["report", str(wave_dir), "--out", str(out_dir)]) == 0
    assert (out_dir / "catalog-summary.md").exists()
    assert (out_dir / "cli-local.md").exists()
    assert (out_dir / "cli-noise.png").exists()


def test_cli_missing_subcommand_exits():
    with pytest.raises(SystemExit):
        main([])
