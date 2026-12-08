"""Plot waveform 3 komponen dengan penanda fase P/S (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .generator import COMPONENTS, Waveform  # noqa: E402


def plot_waveform(
    waveform: Waveform,
    path: str | Path,
    p_time_s: float | None = None,
    s_time_s: float | None = None,
    title: str | None = None,
) -> Path:
    """Simpan PNG waveform Z/N/E dengan garis vertikal P (biru) dan S (merah)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    times = waveform.times()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
    for ax, comp in zip(axes, COMPONENTS):
        ax.plot(times, waveform.data[comp], lw=0.6, color="#333333")
        if p_time_s is not None:
            ax.axvline(p_time_s, color="#1f77b4", lw=1.2, label="P pick")
        if s_time_s is not None:
            ax.axvline(s_time_s, color="#d62728", lw=1.2, label="S pick")
        truth = waveform.ground_truth
        if truth.get("p_time_s") is not None:
            ax.axvline(truth["p_time_s"], color="#1f77b4", lw=0.8, ls="--")
        if truth.get("s_time_s") is not None:
            ax.axvline(truth["s_time_s"], color="#d62728", lw=0.8, ls="--")
        ax.set_ylabel(f"{comp} (mm)")
        ax.grid(alpha=0.3)
    axes[0].set_title(
        title or f"{waveform.event_id} @ {waveform.station} (garis putus = ground truth)"
    )
    if p_time_s is not None or s_time_s is not None:
        axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("waktu (detik)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_sta_lta(
    charfct: np.ndarray, fs: float, path: str | Path, threshold_on: float = 3.5
) -> Path:
    """Simpan PNG fungsi karakteristik STA/LTA dengan garis ambang trigger."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(len(charfct)) / fs
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(times, charfct, lw=0.8, color="#333333")
    ax.axhline(threshold_on, color="#d62728", lw=1.0, ls="--", label="trigger on")
    ax.set_xlabel("waktu (detik)")
    ax.set_ylabel("STA/LTA")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
