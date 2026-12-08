"""STA/LTA rekursif dan logika trigger on/off.

Mengikuti formulasi rekursif Evans & Allen sebagaimana diimplementasikan
ObsPy (obspy.signal.trigger.recursive_sta_lta_py):

    sta_i = csta * x_i^2 + (1-csta) * sta_{i-1}
    lta_i = clta * x_i^2 + (1-clta) * lta_{i-1}
    CF_i  = sta_i / lta_i,   dengan CF[:nlta] = 0 (pemanasan)

Konsep trigger STA/LTA untuk deteksi gempa dipopulerkan Allen (1978).
Lihat docs/RESEARCH.md untuk referensi.
"""

from __future__ import annotations

import numpy as np


def recursive_sta_lta(x: np.ndarray, nsta: int, nlta: int) -> np.ndarray:
    """Fungsi karakteristik STA/LTA rekursif dari trace x.

    nsta/nlta dalam satuan sampel. Mengembalikan array sepanjang len(x);
    nlta sampel pertama bernilai 0 (periode pemanasan LTA).
    """
    if nsta < 1 or nlta < 1:
        raise ValueError("nsta dan nlta harus >= 1")
    if nsta >= nlta:
        raise ValueError("nsta harus lebih kecil dari nlta")
    a = np.square(np.asarray(x, dtype=float))
    ndat = len(a)
    charfct = np.zeros(ndat, dtype=float)
    if ndat == 0:
        return charfct
    csta = 1.0 / nsta
    clta = 1.0 / nlta
    sta = 0.0
    lta = np.finfo(float).tiny
    icsta = 1.0 - csta
    iclta = 1.0 - clta
    for i in range(1, ndat):
        sta = csta * a[i] + icsta * sta
        lta = clta * a[i] + iclta * lta
        charfct[i] = sta / lta
    charfct[:nlta] = 0.0
    return charfct


def classic_sta_lta(x: np.ndarray, nsta: int, nlta: int) -> np.ndarray:
    """STA/LTA klasik (jendela geser) sebagai pembanding/pengujian."""
    if nsta < 1 or nlta < 1:
        raise ValueError("nsta dan nlta harus >= 1")
    a = np.square(np.asarray(x, dtype=float))
    ndat = len(a)
    charfct = np.zeros(ndat, dtype=float)
    if ndat <= nlta:
        return charfct
    cumsum = np.concatenate([[0.0], np.cumsum(a)])
    for i in range(nlta, ndat):
        sta = (cumsum[i] - cumsum[i - nsta]) / nsta
        lta = (cumsum[i - nsta] - cumsum[i - nsta - (nlta - nsta)]) / (nlta - nsta) \
            if nlta > nsta else sta
        charfct[i] = sta / lta if lta > 0 else 0.0
    return charfct


def trigger_onset(
    charfct: np.ndarray, threshold_on: float, threshold_off: float
) -> list[tuple[int, int]]:
    """Interval (on, off) saat CF melewati ambang on lalu turun di bawah off.

    Hysteresis on > off mencegah trigger bergetar (chattering) di sekitar
    satu ambang. Interval yang masih terbuka di akhir trace ditutup di
    sampel terakhir.
    """
    if threshold_off >= threshold_on:
        raise ValueError("threshold_off harus lebih kecil dari threshold_on")
    intervals: list[tuple[int, int]] = []
    triggered = False
    on_index = 0
    for i, value in enumerate(charfct):
        if not triggered and value >= threshold_on:
            triggered = True
            on_index = i
        elif triggered and value < threshold_off:
            triggered = False
            intervals.append((on_index, i))
    if triggered:
        intervals.append((on_index, len(charfct) - 1))
    return intervals
