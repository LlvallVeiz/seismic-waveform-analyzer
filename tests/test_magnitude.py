"""Tes jarak S-P dan magnitudo: nilai hitung tangan."""

import math

import pytest

from seismic_analyzer.config import VelocityModel
from seismic_analyzer.magnitude import (
    amplitude_for_magnitude_mm,
    distance_from_sp_km,
    local_magnitude,
    sp_time_s,
    travel_time_s,
)


def test_km_per_sp_second_hand_value():
    # Vp*Vs/(Vp-Vs) = 6.0*3.46/2.54 = 8.173228... km per detik S-P
    assert VelocityModel().km_per_sp_second == pytest.approx(20.76 / 2.54, rel=1e-12)


def test_vp_vs_ratio():
    assert VelocityModel().vp_vs_ratio == pytest.approx(6.0 / 3.46, rel=1e-12)
    assert VelocityModel().vp_vs_ratio == pytest.approx(1.734, abs=1e-3)


def test_distance_from_sp_hand_value():
    # dt=10 dtk -> 10 * 8.173228 = 81.73228 km
    assert distance_from_sp_km(10.0) == pytest.approx(81.73228346456693, rel=1e-9)


def test_sp_time_inverse_of_distance():
    for d in (10.0, 40.0, 100.0, 350.0, 800.0):
        assert distance_from_sp_km(sp_time_s(d)) == pytest.approx(d, rel=1e-12)


def test_sp_time_hand_value():
    # D=100: 100*(1/3.46 - 1/6) = 100*(0.289017-0.166667) = 12.2351 dtk
    assert sp_time_s(100.0) == pytest.approx(100 * (1 / 3.46 - 1 / 6.0), rel=1e-12)


def test_travel_times():
    assert travel_time_s(60.0, "P") == pytest.approx(10.0)
    assert travel_time_s(34.6, "S") == pytest.approx(10.0)
    assert travel_time_s(120.0, "S") > travel_time_s(120.0, "P")


def test_travel_time_invalid_phase():
    with pytest.raises(ValueError):
        travel_time_s(10.0, "X")


def test_negative_distance_rejected():
    with pytest.raises(ValueError):
        sp_time_s(-1.0)
    with pytest.raises(ValueError):
        distance_from_sp_km(-0.5)


def test_magnitude_reference_point():
    # Definisi Richter: 1 mm pada 100 km -> ML 3.0
    assert local_magnitude(1.0, 100.0) == pytest.approx(3.0, abs=1e-12)


def test_magnitude_tenfold_amplitude_adds_one():
    assert local_magnitude(10.0, 100.0) == pytest.approx(4.0, abs=1e-12)
    assert local_magnitude(0.1, 100.0) == pytest.approx(2.0, abs=1e-12)


def test_magnitude_distance_correction_hand_value():
    # A=1mm, D=200: 3 + 1.5*log10(2) + 100/(500*ln10)
    expected = 3.0 + 1.5 * math.log10(2.0) + 100.0 / (500.0 * math.log(10.0))
    assert local_magnitude(1.0, 200.0) == pytest.approx(expected, rel=1e-12)
    assert local_magnitude(1.0, 200.0) == pytest.approx(3.5384, abs=1e-3)


def test_amplitude_model_reference():
    assert amplitude_for_magnitude_mm(3.0, 100.0) == pytest.approx(1.0)
    assert amplitude_for_magnitude_mm(5.0, 100.0) == pytest.approx(100.0)


def test_amplitude_decreases_with_distance():
    amps = [amplitude_for_magnitude_mm(4.0, d) for d in (20, 50, 100, 300, 600)]
    assert all(a > b for a, b in zip(amps, amps[1:]))


def test_magnitude_amplitude_roundtrip():
    for ml, d in [(2.0, 25.0), (3.2, 40.0), (5.0, 350.0), (5.8, 600.0), (4.5, 120.0)]:
        amp = amplitude_for_magnitude_mm(ml, d)
        assert local_magnitude(amp, d) == pytest.approx(ml, abs=1e-9)


def test_magnitude_invalid_inputs():
    with pytest.raises(ValueError):
        local_magnitude(0.0, 100.0)
    with pytest.raises(ValueError):
        local_magnitude(1.0, 0.0)
    with pytest.raises(ValueError):
        amplitude_for_magnitude_mm(3.0, -5.0)


def test_custom_velocity_model():
    vel = VelocityModel(vp_km_s=8.0, vs_km_s=4.0)
    # D = dt * 8*4/(8-4) = 8*dt
    assert distance_from_sp_km(5.0, vel) == pytest.approx(40.0)
    assert sp_time_s(40.0, vel) == pytest.approx(5.0)
