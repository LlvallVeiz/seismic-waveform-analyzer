"""Tes fitur waveform dan aturan klasifikasi."""

import numpy as np
import pytest

from seismic_analyzer.classify import classify_event, is_noise_like
from seismic_analyzer.features import (
    dominant_frequency_hz,
    horizontal_peak_amplitude,
    peak_amplitude,
    rms,
    signal_duration_s,
    signal_to_noise_ratio,
)


def test_rms_hand_value():
    assert rms(np.array([3.0, 4.0])) == pytest.approx(np.sqrt(12.5))
    assert rms(np.zeros(10)) == 0.0


def test_peak_amplitude_after_start():
    x = np.array([5.0, 1.0, -3.0, 2.0])
    assert peak_amplitude(x, fs=1.0, start_s=0.0) == pytest.approx(5.0)
    assert peak_amplitude(x, fs=1.0, start_s=1.0) == pytest.approx(3.0)


def test_horizontal_peak_amplitude():
    n = np.array([0.0, 2.0])
    e = np.array([-4.0, 0.0])
    assert horizontal_peak_amplitude(n, e, fs=1.0) == pytest.approx(4.0)


def test_snr_hand_value():
    fs = 100.0
    x = np.concatenate([0.1 * np.ones(1000), 1.0 * np.ones(1000)])
    # RMS noise 0.1, RMS sinyal 1.0 -> SNR 10
    assert signal_to_noise_ratio(x, fs, p_time_s=10.0) == pytest.approx(10.0, rel=0.05)


def test_snr_zero_noise_returns_zero():
    x = np.zeros(2000)
    assert signal_to_noise_ratio(x, 100.0, p_time_s=10.0) == 0.0


def test_duration_of_burst():
    fs = 100.0
    x = np.zeros(3000)
    x[1000:1500] = 1.0  # burst 5 dtk mulai 10 dtk
    duration = signal_duration_s(x, fs, p_time_s=10.0, noise_rms_value=0.1)
    assert duration == pytest.approx(5.0, abs=1.5)


def test_dominant_frequency_sine():
    fs = 100.0
    t = np.arange(2000) / fs
    x = np.sin(2 * np.pi * 7.0 * t)
    assert dominant_frequency_hz(x, fs, 0.0, 20.0) == pytest.approx(7.0, abs=0.3)


def test_dominant_frequency_short_segment():
    assert dominant_frequency_hz(np.ones(4), 100.0, 0.0, 0.04) == 0.0


def test_classify_no_pick_is_noise():
    assert classify_event(False, snr=100, duration_s=30, distance_km=10) == "noise"


def test_classify_low_snr_is_noise():
    assert classify_event(True, snr=1.5, duration_s=30, distance_km=10) == "noise"


def test_classify_short_duration_is_glitch():
    assert classify_event(True, snr=50, duration_s=0.5, distance_km=10) == "glitch"


def test_classify_local():
    assert classify_event(True, snr=50, duration_s=20, distance_km=40) == "local"


def test_classify_regional():
    assert classify_event(True, snr=50, duration_s=60, distance_km=350) == "regional"


def test_classify_boundary_distance_100_is_local():
    assert classify_event(True, snr=50, duration_s=20, distance_km=100.0) == "local"
    assert classify_event(True, snr=50, duration_s=20, distance_km=100.1) == "regional"


def test_is_noise_like():
    assert is_noise_like("noise")
    assert is_noise_like("glitch")
    assert not is_noise_like("local")
    assert not is_noise_like("regional")
