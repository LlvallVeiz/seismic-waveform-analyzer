"""IO waveform (NPZ + JSON ground truth) dan katalog (CSV/JSON)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .generator import COMPONENTS, Waveform

CATALOG_FIELDS = [
    "event_id",
    "station",
    "classification",
    "p_time_s",
    "s_time_s",
    "sp_time_s",
    "distance_km",
    "magnitude_ml",
    "peak_amplitude_mm",
    "snr",
    "duration_s",
    "dominant_frequency_hz",
    "sp_amplitude_ratio",
    "max_sta_lta",
    "n_triggers",
]


def save_waveform(waveform: Waveform, path: str | Path) -> Path:
    """Simpan waveform ke NPZ; ground truth sebagai JSON di dalam arsip."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **{f"data_{comp}": waveform.data[comp] for comp in COMPONENTS},
        event_id=waveform.event_id,
        station=waveform.station,
        sampling_rate_hz=waveform.sampling_rate_hz,
        ground_truth_json=json.dumps(waveform.ground_truth),
    )
    return path


def load_waveform(path: str | Path) -> Waveform:
    """Muat waveform dari NPZ hasil save_waveform."""
    with np.load(Path(path), allow_pickle=False) as archive:
        data = {comp: archive[f"data_{comp}"] for comp in COMPONENTS}
        return Waveform(
            event_id=str(archive["event_id"]),
            station=str(archive["station"]),
            sampling_rate_hz=float(archive["sampling_rate_hz"]),
            data=data,
            ground_truth=json.loads(str(archive["ground_truth_json"])),
        )


def write_catalog_csv(rows: list[dict], path: str | Path) -> Path:
    """Tulis katalog ke CSV dengan kolom CATALOG_FIELDS."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATALOG_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in CATALOG_FIELDS})
    return path


def write_catalog_json(rows: list[dict], path: str | Path) -> Path:
    """Tulis katalog ke JSON (list of objects)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return path


def read_catalog_csv(path: str | Path) -> list[dict]:
    """Baca katalog CSV kembali sebagai list dict (nilai tetap string)."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
