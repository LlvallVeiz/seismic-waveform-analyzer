"""Generator waveform seismik sintetik deterministik (3 komponen Z/N/E).

Model (edukasi, terdokumentasi — bukan simulasi propagasi gelombang
penuh):

- Waktu tiba: tP diberikan langsung atau dari waktu asal + D/Vp;
  tS = tP + (tS-tP) dari model kecepatan homogen (config.VelocityModel).
- Tiap fase adalah burst noise terfilter bandpass yang dimodulasi
  envelope naik-turun eksponensial. Amplitudo P lebih kecil dari S;
  P dominan di komponen vertikal (Z), S dominan di horizontal (N/E).
- Coda: ekor noise terfilter ber-amplitudo meluruh setelah S.
- Amplitudo puncak horizontal mengikuti model magnitudo edukasi di
  magnitude.py, sehingga ML benar dapat dipulihkan estimator.
- Noise latar: campuran noise berwarna (1/f) + putih.
- Opsional: spike/glitch impulsif.

Semua keacakan berasal dari numpy Generator dengan seed tetap, jadi
(seed, parameter) yang sama selalu menghasilkan waveform yang sama.
Satuan amplitudo: mm ekuivalen Wood-Anderson (sesuai model ML).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .config import DEFAULT_MAGNITUDE, DEFAULT_VELOCITY, MagnitudeModel, VelocityModel
from .magnitude import amplitude_for_magnitude_mm, sp_time_s, travel_time_s
from .noise import add_spikes, colored_noise, white_noise

COMPONENTS = ("Z", "N", "E")


@dataclass
class EventSpec:
    """Spesifikasi satu event sintetik."""

    event_id: str
    distance_km: float
    magnitude: float
    duration_s: float = 120.0
    sampling_rate_hz: float = 100.0
    origin_time_s: float = 20.0
    noise_level_mm: float = 0.002
    colored_fraction: float = 0.7
    spike_count: int = 0
    spike_amplitude_mm: float = 0.05
    seed: int = 42
    station: str = "STA01"
    kind: str = "event"  # "event" | "noise"


@dataclass
class Waveform:
    """Waveform 3 komponen + ground truth."""

    event_id: str
    station: str
    sampling_rate_hz: float
    data: dict[str, np.ndarray]
    ground_truth: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return len(next(iter(self.data.values())))

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sampling_rate_hz

    def times(self) -> np.ndarray:
        return np.arange(self.n_samples) / self.sampling_rate_hz


def _bandpass_noise(
    n: int, fs: float, low: float, high: float, rng: np.random.Generator
) -> np.ndarray:
    """Noise putih terfilter bandpass Butterworth, ternormalisasi RMS 1."""
    x = white_noise(n, rng)
    high = min(high, 0.45 * fs)
    sos = signal.butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    rms = float(np.sqrt(np.mean(y**2)))
    return y / rms if rms > 0 else y


def _envelope(
    n: int, fs: float, onset_s: float, rise_s: float, decay_s: float
) -> np.ndarray:
    """Envelope fase: 0 sebelum onset, naik eksponensial lalu meluruh."""
    t = np.arange(n) / fs
    dt = t - onset_s
    env = np.zeros(n)
    mask = dt >= 0
    env[mask] = (1.0 - np.exp(-dt[mask] / rise_s)) * np.exp(-dt[mask] / decay_s)
    peak = env.max()
    return env / peak if peak > 0 else env


def generate_event(
    spec: EventSpec,
    velocity: VelocityModel = DEFAULT_VELOCITY,
    magnitude_model: MagnitudeModel = DEFAULT_MAGNITUDE,
) -> Waveform:
    """Bangkitkan waveform sintetik sesuai spesifikasi."""
    if spec.sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz harus positif")
    if spec.duration_s <= 0:
        raise ValueError("duration_s harus positif")
    if spec.kind not in ("event", "noise"):
        raise ValueError(f"kind tidak dikenal: {spec.kind!r}")

    fs = spec.sampling_rate_hz
    n = int(round(spec.duration_s * fs))
    rng = np.random.default_rng(spec.seed)

    # Noise latar: campuran berwarna + putih, diskalakan ke noise_level.
    data: dict[str, np.ndarray] = {}
    for comp in COMPONENTS:
        colored = colored_noise(n, rng, exponent=1.0)
        white = white_noise(n, rng)
        mix = spec.colored_fraction * colored + (1.0 - spec.colored_fraction) * white
        mix = mix / np.sqrt(np.mean(mix**2))
        data[comp] = spec.noise_level_mm * mix

    ground_truth: dict = {
        "event_id": spec.event_id,
        "station": spec.station,
        "kind": spec.kind,
        "seed": spec.seed,
        "sampling_rate_hz": fs,
        "distance_km": spec.distance_km if spec.kind == "event" else None,
        "magnitude": spec.magnitude if spec.kind == "event" else None,
        "p_time_s": None,
        "s_time_s": None,
        "sp_time_s": None,
        "peak_amplitude_mm": None,
    }

    if spec.kind == "event":
        if spec.distance_km <= 0:
            raise ValueError("distance_km harus positif untuk event")
        t_p = spec.origin_time_s + travel_time_s(spec.distance_km, "P", velocity)
        t_s = spec.origin_time_s + travel_time_s(spec.distance_km, "S", velocity)
        if t_s >= spec.duration_s:
            raise ValueError(
                f"fase S ({t_s:.1f} dtk) di luar durasi rekaman {spec.duration_s} dtk"
            )
        peak_amp = amplitude_for_magnitude_mm(
            spec.magnitude, spec.distance_km, magnitude_model
        )

        # Event lokal: frekuensi lebih tinggi & coda lebih pendek.
        regional = spec.distance_km >= 100.0
        p_band = (1.5, 8.0) if regional else (2.0, 12.0)
        s_band = (1.0, 6.0) if regional else (1.5, 9.0)
        p_decay = 6.0 if regional else 2.5
        s_decay = 25.0 if regional else 8.0
        coda_decay = 40.0 if regional else 15.0

        p_env = _envelope(n, fs, t_p, rise_s=0.15, decay_s=p_decay)
        s_env = _envelope(n, fs, t_s, rise_s=0.4, decay_s=s_decay)
        coda_env = _envelope(n, fs, t_s, rise_s=1.0, decay_s=coda_decay)

        # Bobot komponen: P dominan Z; S dominan horizontal.
        p_weights = {"Z": 0.45, "N": 0.18, "E": 0.18}
        s_weights = {"Z": 0.30, "N": 0.85, "E": 0.70}
        coda_weights = {"Z": 0.20, "N": 0.30, "E": 0.30}

        for comp in COMPONENTS:
            p_wave = _bandpass_noise(n, fs, p_band[0], p_band[1], rng)
            s_wave = _bandpass_noise(n, fs, s_band[0], s_band[1], rng)
            coda_wave = _bandpass_noise(n, fs, s_band[0], s_band[1], rng)
            signal_comp = peak_amp * (
                p_weights[comp] * p_env * p_wave
                + s_weights[comp] * s_env * s_wave
                + coda_weights[comp] * coda_env * coda_wave
            )
            data[comp] = data[comp] + signal_comp

        # Skalakan ulang agar amplitudo puncak horizontal tepat = model.
        horiz_peak = max(
            float(np.max(np.abs(data["N"]))), float(np.max(np.abs(data["E"])))
        )
        if horiz_peak > 0:
            scale = peak_amp / horiz_peak
            for comp in COMPONENTS:
                data[comp] = data[comp] * scale

        ground_truth.update(
            {
                "p_time_s": t_p,
                "s_time_s": t_s,
                "sp_time_s": sp_time_s(spec.distance_km, velocity),
                "peak_amplitude_mm": peak_amp,
                "origin_time_s": spec.origin_time_s,
            }
        )

    if spec.spike_count > 0:
        for comp in COMPONENTS:
            data[comp] = add_spikes(
                data[comp], rng, spec.spike_count, spec.spike_amplitude_mm
            )

    return Waveform(
        event_id=spec.event_id,
        station=spec.station,
        sampling_rate_hz=fs,
        data=data,
        ground_truth=ground_truth,
    )
