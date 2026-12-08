"""Pembangkit noise seismik sintetik: putih, berwarna (pink-ish), spike."""

from __future__ import annotations

import numpy as np


def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Noise Gaussian putih ber-rata-rata nol, simpangan baku ~1."""
    return rng.standard_normal(n)


def colored_noise(n: int, rng: np.random.Generator, exponent: float = 1.0) -> np.ndarray:
    """Noise berwarna dengan spektrum daya ~ 1/f^exponent (pink bila 1.0).

    Dibangun di domain frekuensi: amplitudo Fourier diskalakan f^(-exp/2),
    fase acak dari rng, lalu dinormalisasi ke simpangan baku 1.
    """
    if n < 4:
        return white_noise(n, rng)
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = freqs[nonzero] ** (-exponent / 2.0)
    colored = np.fft.irfft(spectrum * scale, n=n)
    std = colored.std()
    if std > 0:
        colored = colored / std
    return colored


def add_spikes(
    x: np.ndarray,
    rng: np.random.Generator,
    count: int,
    amplitude: float,
    width: int = 1,
) -> np.ndarray:
    """Tambahkan spike/glitch impulsif pada posisi acak (deterministik via rng)."""
    out = x.copy()
    n = len(out)
    if count <= 0 or n == 0:
        return out
    positions = rng.integers(0, n, size=count)
    signs = rng.choice([-1.0, 1.0], size=count)
    for pos, sign in zip(positions, signs):
        end = min(n, pos + max(1, width))
        out[pos:end] += sign * amplitude
    return out
