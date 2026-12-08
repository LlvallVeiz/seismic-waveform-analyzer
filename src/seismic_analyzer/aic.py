"""Picker refinement berbasis Akaike Information Criterion (AIC).

Fungsi AIC Maeda (1985) untuk deret waktu x sepanjang N:

    AIC(k) = k * log(var(x[0:k])) + (N-k-1) * log(var(x[k:N]))

Onset fase diambil sebagai k yang meminimalkan AIC: titik di mana
deret paling baik dijelaskan sebagai dua segmen stasioner berbeda
(noise sebelum onset, sinyal sesudahnya). AIC dipakai di sini untuk
memperhalus pick kasar dari trigger STA/LTA, mengikuti praktik
umum (mis. AR-AIC; lihat docs/RESEARCH.md).
"""

from __future__ import annotations

import numpy as np


def aic_function(x: np.ndarray) -> np.ndarray:
    """Nilai AIC(k) untuk k = 1..N-2 (array sepanjang N, tepi = +inf)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    aic = np.full(n, np.inf)
    if n < 4:
        return aic
    # Variansi segmen via cumulative sum agar O(N).
    csum = np.concatenate([[0.0], np.cumsum(x)])
    csum2 = np.concatenate([[0.0], np.cumsum(x * x)])

    def segment_var(start: int, end: int) -> float:
        count = end - start
        if count < 2:
            return np.finfo(float).tiny
        s = csum[end] - csum[start]
        s2 = csum2[end] - csum2[start]
        var = (s2 - s * s / count) / (count - 1)
        return max(var, np.finfo(float).tiny)

    for k in range(1, n - 1):
        var_before = segment_var(0, k)
        var_after = segment_var(k, n)
        aic[k] = k * np.log(var_before) + (n - k - 1) * np.log(var_after)
    return aic


def aic_pick(x: np.ndarray) -> int:
    """Indeks onset = argmin AIC. Mengembalikan 0 untuk trace terlalu pendek."""
    aic = aic_function(x)
    if not np.any(np.isfinite(aic)):
        return 0
    return int(np.argmin(aic))


def refine_pick_aic(
    x: np.ndarray, coarse_index: int, pre_samples: int, post_samples: int
) -> int:
    """Perhalus pick kasar dengan AIC pada jendela di sekitarnya."""
    n = len(x)
    start = max(0, coarse_index - pre_samples)
    end = min(n, coarse_index + post_samples)
    if end - start < 8:
        return coarse_index
    local = aic_pick(x[start:end])
    return start + local
