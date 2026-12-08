"""Konfigurasi terpusat untuk seismic-waveform-analyzer.

Semua konstanta fisika dan parameter algoritma dikumpulkan di sini agar
mudah diaudit dan diubah tanpa menyentuh logika pemrosesan.

Model kecepatan (edukasi, kerak homogen):
    Vp = 6.0 km/s, Vs = 3.46 km/s  ->  Vp/Vs = 1.734
Rasio Vp/Vs ~1.73 adalah nilai klasik medium Poisson (nu = 0.25) yang
banyak dipakai untuk kerak kontinental atas; lihat docs/RESEARCH.md.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VelocityModel:
    """Model kecepatan gelombang badan satu lapis (homogen)."""

    vp_km_s: float = 6.0
    vs_km_s: float = 3.46

    @property
    def vp_vs_ratio(self) -> float:
        return self.vp_km_s / self.vs_km_s

    @property
    def km_per_sp_second(self) -> float:
        """Jarak (km) per detik selisih S-P: D = dt * Vp*Vs/(Vp-Vs)."""
        return self.vp_km_s * self.vs_km_s / (self.vp_km_s - self.vs_km_s)


@dataclass(frozen=True)
class MagnitudeModel:
    """Model magnitudo lokal edukasi ala Richter.

    Definisi acuan (Richter 1935): ML = 3.0 untuk amplitudo maksimum
    1 mm (ekuivalen Wood-Anderson) pada jarak 100 km. Amplitudo model:

        A(D) = 10^(ML-3) * (100/D)^spreading * exp(-(D-100)/atten_km)

    Inversnya dipakai sebagai estimator:

        ML = log10(A) + 3 + spreading*log10(D/100) + (D-100)/(atten_km*ln10)

    Ini model edukasi yang konsisten internal (generator memakai model
    yang sama), BUKAN kalibrasi jaringan nyata. Lihat docs/RESEARCH.md.
    """

    reference_distance_km: float = 100.0
    reference_amplitude_mm: float = 1.0
    reference_magnitude: float = 3.0
    spreading_exponent: float = 1.5
    attenuation_length_km: float = 500.0


@dataclass(frozen=True)
class PreprocessConfig:
    """Parameter preprocessing waveform."""

    bandpass_low_hz: float = 1.0
    bandpass_high_hz: float = 15.0
    filter_order: int = 4
    taper_fraction: float = 0.05


@dataclass(frozen=True)
class PickerConfig:
    """Parameter deteksi fase STA/LTA + refinement AIC."""

    sta_seconds: float = 0.5
    lta_seconds: float = 10.0
    trigger_on: float = 3.5
    trigger_off: float = 1.5
    aic_pre_seconds: float = 2.0
    aic_post_seconds: float = 3.0
    min_sp_seconds: float = 0.5
    s_search_max_seconds: float = 120.0


@dataclass(frozen=True)
class ClassifyConfig:
    """Ambang aturan klasifikasi event (terdokumentasi di classify.py)."""

    local_max_distance_km: float = 100.0
    glitch_max_duration_s: float = 2.0
    min_snr: float = 3.0


DEFAULT_VELOCITY = VelocityModel()
DEFAULT_MAGNITUDE = MagnitudeModel()
DEFAULT_PREPROCESS = PreprocessConfig()
DEFAULT_PICKER = PickerConfig()
DEFAULT_CLASSIFY = ClassifyConfig()
