"""Tes preprocessing & noise."""

import numpy as np
import pytest

from seismic_analyzer.noise import add_spikes, colored_noise, white_noise
from seismic_analyzer.preprocess import (
    bandpass_filter,
    cosine_taper,
    demean,
    detrend_linear,
    normalize_max,
    preprocess_trace,
)


def test_demean_zero_mean():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.mean(demean(x)) == pytest.approx(0.0, abs=1e-12)


def test_detrend_removes_ramp():
    x = np.arange(100, dtype=float) * 0.5 + 3.0
    y = detrend_linear(x)
    assert np.max(np.abs(y)) < 1e-8


def test_taper_endpoints_zero():
    x = np.ones(1000)
    y = cosine_taper(x, 0.05)
    assert y[0] == pytest.approx(0.0, abs=1e-12)
    assert y[-1] == pytest.approx(0.0, abs=1e-12)
    assert y[500] == pytest.approx(1.0)


def test_taper_zero_fraction_unchanged():
    x = np.ones(10)
    assert np.array_equal(cosine_taper(x, 0.0), x)


def test_bandpass_attenuates_out_of_band():
    fs = 100.0
    t = np.arange(5000) / fs
    low = np.sin(2 * np.pi * 0.2 * t)   # di bawah pita 1-15 Hz
    mid = np.sin(2 * np.pi * 5.0 * t)   # di dalam pita
    y_low = bandpass_filter(low, fs)
    y_mid = bandpass_filter(mid, fs)
    # abaikan transien awal filter kausal
    assert np.sqrt(np.mean(y_low[1000:]**2)) < 0.1 * np.sqrt(np.mean(low[1000:]**2))
    assert np.sqrt(np.mean(y_mid[1000:]**2)) > 0.7 * np.sqrt(np.mean(mid[1000:]**2))


def test_bandpass_invalid_band_rejected():
    with pytest.raises(ValueError):
        bandpass_filter(np.zeros(100), 100.0, low_hz=20.0, high_hz=10.0)
    with pytest.raises(ValueError):
        bandpass_filter(np.zeros(100), 100.0, low_hz=1.0, high_hz=60.0)


def test_normalize_max():
    x = np.array([0.5, -2.0, 1.0])
    y = normalize_max(x)
    assert np.max(np.abs(y)) == pytest.approx(1.0)


def test_normalize_max_zero_signal():
    x = np.zeros(5)
    assert np.array_equal(normalize_max(x), x)


def test_preprocess_trace_preserves_length(step_signal):
    y = preprocess_trace(step_signal, 100.0)
    assert len(y) == len(step_signal)


def test_white_noise_statistics():
    rng = np.random.default_rng(3)
    x = white_noise(20000, rng)
    assert abs(np.mean(x)) < 0.05
    assert np.std(x) == pytest.approx(1.0, abs=0.05)


def test_colored_noise_normalized_and_lowfreq_heavy():
    rng = np.random.default_rng(3)
    x = colored_noise(8192, rng, exponent=1.0)
    assert np.std(x) == pytest.approx(1.0, abs=0.05)
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    low_power = spectrum[1:20].mean()
    high_power = spectrum[1000:2000].mean()
    assert low_power > 5 * high_power


def test_add_spikes_count_and_amplitude():
    rng = np.random.default_rng(0)
    x = np.zeros(1000)
    y = add_spikes(x, rng, count=3, amplitude=2.0)
    assert np.count_nonzero(y) == 3
    assert set(np.abs(y[y != 0])) == {2.0}
    assert np.count_nonzero(x) == 0  # input tidak dimutasi


def test_add_spikes_zero_count():
    rng = np.random.default_rng(0)
    x = np.ones(10)
    assert np.array_equal(add_spikes(x, rng, 0, 5.0), x)
