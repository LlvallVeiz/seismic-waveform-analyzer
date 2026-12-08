"""Pemrosesan batch: banyak waveform -> katalog + ringkasan statistik."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .classify import is_noise_like
from .io import load_waveform
from .pipeline import AnalysisResult, analyze_waveform


def analyze_directory(directory: str | Path) -> list[AnalysisResult]:
    """Analisis semua file *.npz di direktori (terurut nama)."""
    paths = sorted(Path(directory).glob("*.npz"))
    results = []
    for path in paths:
        waveform = load_waveform(path)
        results.append(analyze_waveform(waveform))
    return results


def catalog_rows(results: list[AnalysisResult]) -> list[dict]:
    """Konversi hasil analisis ke baris katalog (dict)."""
    return [result.to_dict() for result in results]


def summarize_catalog(results: list[AnalysisResult]) -> dict:
    """Ringkasan katalog: hitungan kelas, rentang magnitudo/jarak."""
    counts = Counter(result.classification for result in results)
    magnitudes = [r.magnitude_ml for r in results if r.magnitude_ml is not None]
    distances = [r.distance_km for r in results if r.distance_km is not None]
    return {
        "n_events": len(results),
        "counts_by_class": dict(counts),
        "n_noise_like": sum(1 for r in results if is_noise_like(r.classification)),
        "magnitude_min": min(magnitudes) if magnitudes else None,
        "magnitude_max": max(magnitudes) if magnitudes else None,
        "distance_min_km": min(distances) if distances else None,
        "distance_max_km": max(distances) if distances else None,
    }
