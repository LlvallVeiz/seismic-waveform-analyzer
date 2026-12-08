"""Orkestrasi picking fase P dan S.

Alur:
1. P: STA/LTA rekursif pada komponen Z terfilter -> interval trigger.
   Tiap interval kandidat diperhalus dengan AIC pada energi terhaluskan,
   lalu divalidasi dengan rasio SNR lokal (RMS sesudah pick / RMS
   sebelum pick). Kandidat pertama yang lolos SNR diterima — ini
   menolak false trigger dari fluktuasi noise berwarna.
2. S: STA/LTA rekursif pada energi horizontal yang DIMULAI ULANG dari
   pick P (baseline LTA = level coda P, bukan noise pra-event, agar
   onset P sendiri tidak ikut terdeteksi sebagai S), dengan LTA lebih
   pendek; refinement AIC pada envelope horizontal. Bila tidak ada
   trigger, fallback AIC langsung pada jendela pencarian.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aic import aic_pick, refine_pick_aic
from .config import DEFAULT_PICKER, PickerConfig
from .stalta import recursive_sta_lta, trigger_onset

_S_LTA_SECONDS = 3.0
_S_TRIGGER_ON = 3.0
_P_MIN_SNR_RATIO = 2.5


@dataclass
class PhasePicks:
    """Hasil picking satu event (waktu dalam detik dari awal rekaman)."""

    p_time_s: float | None
    s_time_s: float | None
    p_trigger_index: int | None
    s_trigger_index: int | None
    max_sta_lta: float
    n_triggers: int

    @property
    def sp_time_s(self) -> float | None:
        if self.p_time_s is None or self.s_time_s is None:
            return None
        return self.s_time_s - self.p_time_s


def horizontal_energy(n_trace: np.ndarray, e_trace: np.ndarray) -> np.ndarray:
    """Amplitudo horizontal gabungan sqrt(N^2+E^2)."""
    return np.sqrt(np.asarray(n_trace) ** 2 + np.asarray(e_trace) ** 2)


def smoothed_energy(x: np.ndarray, fs: float, window_s: float = 0.1) -> np.ndarray:
    """Energi x^2 terhaluskan moving-average — basis refinement AIC."""
    energy = np.square(np.asarray(x, dtype=float))
    win = max(1, int(round(window_s * fs)))
    if win <= 1:
        return energy
    kernel = np.ones(win) / win
    return np.convolve(energy, kernel, mode="same")


def _local_snr_ratio(x: np.ndarray, fs: float, pick_idx: int) -> float:
    """RMS 3 dtk sesudah pick dibagi RMS 5 dtk sebelum pick."""
    before = x[max(0, pick_idx - int(5 * fs)):pick_idx]
    after = x[pick_idx:pick_idx + int(3 * fs)]
    if len(before) < int(fs) or len(after) < int(fs):
        return 0.0
    rms_before = float(np.sqrt(np.mean(before**2)))
    rms_after = float(np.sqrt(np.mean(after**2)))
    return rms_after / rms_before if rms_before > 0 else 0.0


def pick_p_phase(
    z_trace: np.ndarray, fs: float, config: PickerConfig = DEFAULT_PICKER
) -> tuple[int | None, int | None, float, int]:
    """Pick P dari komponen Z. Mengembalikan (pick_idx, trigger_idx, max_cf, n_trig)."""
    nsta = max(1, int(round(config.sta_seconds * fs)))
    nlta = max(nsta + 1, int(round(config.lta_seconds * fs)))
    cf = recursive_sta_lta(z_trace, nsta, nlta)
    max_cf = float(np.max(cf)) if len(cf) else 0.0
    intervals = trigger_onset(cf, config.trigger_on, config.trigger_off)
    if not intervals:
        return None, None, max_cf, 0
    energy = smoothed_energy(z_trace, fs)
    pre = int(round(config.aic_pre_seconds * fs))
    post = int(round(config.aic_post_seconds * fs))
    for on_idx, _off_idx in intervals:
        pick_idx = refine_pick_aic(energy, on_idx, pre, post)
        if _local_snr_ratio(z_trace, fs, pick_idx) >= _P_MIN_SNR_RATIO:
            return pick_idx, on_idx, max_cf, len(intervals)
    return None, None, max_cf, len(intervals)


def pick_s_phase(
    horiz: np.ndarray,
    fs: float,
    p_index: int,
    config: PickerConfig = DEFAULT_PICKER,
) -> tuple[int | None, int | None]:
    """Pick S dari energi horizontal setelah P. Mengembalikan (pick_idx, trigger_idx)."""
    n = len(horiz)
    end = min(n, p_index + int(round(config.s_search_max_seconds * fs)))
    if end - p_index < int(fs):
        return None, None
    segment = horiz[p_index:end]
    nsta = max(1, int(round(config.sta_seconds * fs)))
    nlta = max(nsta + 1, int(round(_S_LTA_SECONDS * fs)))
    cf = recursive_sta_lta(segment, nsta, nlta)
    min_sp = int(round(config.min_sp_seconds * fs))
    cf[:min_sp] = 0.0
    intervals = trigger_onset(cf, _S_TRIGGER_ON, config.trigger_off)
    pre = int(round(config.aic_pre_seconds * fs))
    post = int(round(config.aic_post_seconds * fs))
    envelope = smoothed_energy(horiz, fs)
    if intervals:
        trigger_idx = p_index + intervals[0][0]
        pick_idx = refine_pick_aic(envelope, trigger_idx, pre, post)
        if pick_idx <= p_index + min_sp:
            pick_idx = trigger_idx
        return pick_idx, trigger_idx
    # Fallback: AIC langsung pada envelope jendela pencarian.
    window = envelope[p_index + min_sp:end]
    if len(window) < 8:
        return None, None
    pick_idx = p_index + min_sp + aic_pick(window)
    return pick_idx, None


def pick_phases(
    processed: dict[str, np.ndarray],
    fs: float,
    config: PickerConfig = DEFAULT_PICKER,
) -> PhasePicks:
    """Pick P dan S dari waveform terproses {Z, N, E}."""
    p_idx, p_trig, max_cf, n_trig = pick_p_phase(processed["Z"], fs, config)
    if p_idx is None:
        return PhasePicks(None, None, None, None, max_cf, n_trig)
    horiz = horizontal_energy(processed["N"], processed["E"])
    s_idx, s_trig = pick_s_phase(horiz, fs, p_idx, config)
    return PhasePicks(
        p_time_s=p_idx / fs,
        s_time_s=(s_idx / fs if s_idx is not None else None),
        p_trigger_index=p_trig,
        s_trigger_index=s_trig,
        max_sta_lta=max_cf,
        n_triggers=n_trig,
    )
