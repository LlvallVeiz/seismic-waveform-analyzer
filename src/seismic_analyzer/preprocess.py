"""Preprocessing waveform: demean, detrend, taper, bandpass, normalisasi."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .config import DEFAULT_PREPROCESS, PreprocessConfig


def demean(x: np.ndarray) -> np.ndarray:
    """Kurangi rata-rata (offset DC)."""
    return x - float(np.mean(x))


def detrend_linear(x: np.ndarray) -> np.ndarray:
    """Buang tren linear (scipy.signal.detrend)."""
    return signal.detrend(x, type="linear")


def cosine_taper(x: np.ndarray, fraction: float = 0.05) -> np.ndarray:
    """Taper kosinus di kedua ujung untuk menekan artefak filter."""
    n = len(x)
    if n == 0 or fraction <= 0:
        return x.copy()
    m = int(round(fraction * n))
    if m < 1:
        return x.copy()
    window = np.ones(n)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(m) / m))
    window[:m] = ramp
    window[-m:] = ramp[::-1]
    return x * window


def bandpass_filter(
    x: np.ndarray,
    fs: float,
    low_hz: float = 1.0,
    high_hz: float = 15.0,
    order: int = 4,
) -> np.ndarray:
    """Bandpass Butterworth kausal (sosfilt).

    Filter kausal dipilih agar energi onset tidak bocor ke waktu sebelum
    onset sebenarnya (filter fase-nol sosfiltfilt bersifat akausal dan
    menggeser pick AIC lebih awal — terukur -0,4 s.d. -0,9 dtk pada
    benchmark sintetik proyek ini). Harga yang dibayar: delay grup kecil
    (puluhan ms pada pita 1-15 Hz), jauh lebih kecil dari kebocoran
    akausal tersebut.
    """
    if fs <= 0:
        raise ValueError("fs harus positif")
    nyquist = 0.5 * fs
    if not (0 < low_hz < high_hz < nyquist):
        raise ValueError(
            f"pita filter tidak valid: low={low_hz}, high={high_hz}, nyquist={nyquist}"
        )
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, x)


def normalize_max(x: np.ndarray) -> np.ndarray:
    """Normalisasi ke amplitudo maksimum absolut 1 (untuk tampilan)."""
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return x / peak if peak > 0 else x.copy()


def preprocess_trace(
    x: np.ndarray, fs: float, config: PreprocessConfig = DEFAULT_PREPROCESS
) -> np.ndarray:
    """Rantai preprocessing satu trace: demean -> detrend -> taper -> bandpass."""
    y = demean(np.asarray(x, dtype=float))
    y = detrend_linear(y)
    y = cosine_taper(y, config.taper_fraction)
    y = bandpass_filter(
        y, fs, config.bandpass_low_hz, config.bandpass_high_hz, config.filter_order
    )
    return y


def preprocess_waveform(
    data: dict[str, np.ndarray],
    fs: float,
    config: PreprocessConfig = DEFAULT_PREPROCESS,
) -> dict[str, np.ndarray]:
    """Preprocessing semua komponen waveform."""
    return {comp: preprocess_trace(trace, fs, config) for comp, trace in data.items()}
