"""Pengukuran fitur waveform: SNR, amplitudo, durasi coda, frekuensi dominan."""

from __future__ import annotations

import numpy as np


def rms(x: np.ndarray) -> float:
    """Root-mean-square."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x**2))) if len(x) else 0.0


def signal_to_noise_ratio(
    trace: np.ndarray, fs: float, p_time_s: float, noise_window_s: float = 5.0,
    signal_window_s: float = 5.0,
) -> float:
    """SNR = RMS jendela sinyal sesudah P / RMS jendela noise sebelum P."""
    p_idx = int(round(p_time_s * fs))
    noise = trace[max(0, p_idx - int(noise_window_s * fs)):p_idx]
    signal = trace[p_idx:p_idx + int(signal_window_s * fs)]
    noise_rms = rms(noise)
    if noise_rms <= 0 or len(signal) == 0:
        return 0.0
    return rms(signal) / noise_rms


def peak_amplitude(trace: np.ndarray, fs: float, start_s: float = 0.0) -> float:
    """Amplitudo absolut maksimum sesudah start_s."""
    start = int(round(start_s * fs))
    segment = np.asarray(trace)[start:]
    return float(np.max(np.abs(segment))) if len(segment) else 0.0


def horizontal_peak_amplitude(
    n_trace: np.ndarray, e_trace: np.ndarray, fs: float, start_s: float = 0.0
) -> float:
    """Amplitudo puncak horizontal: maks dari kedua komponen horizontal."""
    return max(
        peak_amplitude(n_trace, fs, start_s), peak_amplitude(e_trace, fs, start_s)
    )


def signal_duration_s(
    trace: np.ndarray,
    fs: float,
    p_time_s: float,
    noise_rms_value: float,
    threshold_factor: float = 2.0,
    sustain_s: float = 2.0,
) -> float:
    """Durasi sinyal: dari P sampai envelope RMS 1 dtk turun di bawah
    threshold_factor * noise_rms secara berkelanjutan selama sustain_s."""
    p_idx = int(round(p_time_s * fs))
    win = max(1, int(round(fs)))
    sustain = max(1, int(round(sustain_s * fs)))
    threshold = threshold_factor * noise_rms_value
    below_run = 0
    end_idx = len(trace)
    for i in range(p_idx, len(trace) - win):
        level = rms(trace[i:i + win])
        if level < threshold:
            below_run += 1
            if below_run >= sustain:
                end_idx = i - sustain + 1
                break
        else:
            below_run = 0
    return max(0.0, (end_idx - p_idx) / fs)


def dominant_frequency_hz(
    trace: np.ndarray, fs: float, start_s: float, end_s: float
) -> float:
    """Frekuensi puncak spektrum amplitudo pada jendela [start, end)."""
    start = int(round(start_s * fs))
    end = int(round(end_s * fs))
    segment = np.asarray(trace, dtype=float)[start:end]
    if len(segment) < 8:
        return 0.0
    segment = segment - np.mean(segment)
    windowed = segment * np.hanning(len(segment))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(segment), d=1.0 / fs)
    if len(spectrum) < 2:
        return 0.0
    spectrum[0] = 0.0  # abaikan DC
    return float(freqs[int(np.argmax(spectrum))])


def sp_amplitude_ratio(
    z_trace: np.ndarray,
    horiz: np.ndarray,
    fs: float,
    p_time_s: float,
    s_time_s: float,
) -> float:
    """Rasio amplitudo S (horizontal, sesudah S) terhadap P (Z, P..S)."""
    p_idx = int(round(p_time_s * fs))
    s_idx = int(round(s_time_s * fs))
    p_amp = float(np.max(np.abs(z_trace[p_idx:s_idx]))) if s_idx > p_idx else 0.0
    s_end = min(len(horiz), s_idx + int(round(5.0 * fs)))
    s_amp = float(np.max(horiz[s_idx:s_end])) if s_end > s_idx else 0.0
    return s_amp / p_amp if p_amp > 0 else 0.0
