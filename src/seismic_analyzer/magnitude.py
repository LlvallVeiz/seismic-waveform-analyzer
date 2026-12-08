"""Jarak dari S-P dan magnitudo lokal edukasi ala Richter.

Jarak (medium homogen, lintasan lurus yang sama untuk P dan S):

    tP = D/Vp,  tS = D/Vs  ->  D = (tS - tP) * Vp*Vs/(Vp - Vs)

Magnitudo: lihat MagnitudeModel di config.py. Estimator ini adalah
invers persis dari model amplitudo generator, sehingga pada data
sintetik tanpa noise ia memulihkan ML benar secara eksak — sifat yang
diuji di tests/test_magnitude.py. Ia TIDAK dikalibrasi ke jaringan
nyata mana pun.
"""

from __future__ import annotations

import math

from .config import DEFAULT_MAGNITUDE, DEFAULT_VELOCITY, MagnitudeModel, VelocityModel


def sp_time_s(distance_km: float, velocity: VelocityModel = DEFAULT_VELOCITY) -> float:
    """Selisih waktu tiba S-P (detik) untuk jarak hiposentral D km."""
    if distance_km < 0:
        raise ValueError("distance_km tidak boleh negatif")
    return distance_km * (1.0 / velocity.vs_km_s - 1.0 / velocity.vp_km_s)


def distance_from_sp_km(
    sp_seconds: float, velocity: VelocityModel = DEFAULT_VELOCITY
) -> float:
    """Jarak (km) dari selisih S-P terukur."""
    if sp_seconds < 0:
        raise ValueError("sp_seconds tidak boleh negatif")
    return sp_seconds * velocity.km_per_sp_second


def travel_time_s(
    distance_km: float, phase: str, velocity: VelocityModel = DEFAULT_VELOCITY
) -> float:
    """Waktu tempuh fase 'P' atau 'S' untuk jarak D km."""
    if distance_km < 0:
        raise ValueError("distance_km tidak boleh negatif")
    if phase == "P":
        return distance_km / velocity.vp_km_s
    if phase == "S":
        return distance_km / velocity.vs_km_s
    raise ValueError(f"fase tidak dikenal: {phase!r}")


def amplitude_for_magnitude_mm(
    magnitude: float,
    distance_km: float,
    model: MagnitudeModel = DEFAULT_MAGNITUDE,
) -> float:
    """Amplitudo maksimum model (mm ekuivalen Wood-Anderson)."""
    if distance_km <= 0:
        raise ValueError("distance_km harus positif")
    d = max(distance_km, 1.0)
    ref = model.reference_distance_km
    return (
        model.reference_amplitude_mm
        * 10.0 ** (magnitude - model.reference_magnitude)
        * (ref / d) ** model.spreading_exponent
        * math.exp(-(d - ref) / model.attenuation_length_km)
    )


def local_magnitude(
    amplitude_mm: float,
    distance_km: float,
    model: MagnitudeModel = DEFAULT_MAGNITUDE,
) -> float:
    """Estimasi ML dari amplitudo maksimum (mm) dan jarak (km).

    ML = log10(A/A_ref) + ML_ref + spreading*log10(D/D_ref)
         + (D - D_ref) / (atten_km * ln 10)
    """
    if amplitude_mm <= 0:
        raise ValueError("amplitude_mm harus positif")
    if distance_km <= 0:
        raise ValueError("distance_km harus positif")
    d = max(distance_km, 1.0)
    ref = model.reference_distance_km
    return (
        math.log10(amplitude_mm / model.reference_amplitude_mm)
        + model.reference_magnitude
        + model.spreading_exponent * math.log10(d / ref)
        + (d - ref) / (model.attenuation_length_km * math.log(10.0))
    )
