"""Fixture bersama untuk tes seismic-waveform-analyzer."""

import numpy as np
import pytest

from seismic_analyzer.generator import EventSpec, generate_event


@pytest.fixture(scope="module")
def local_event():
    spec = EventSpec("evt-local", distance_km=40, magnitude=3.2, duration_s=120, seed=11)
    return generate_event(spec)


@pytest.fixture(scope="module")
def regional_event():
    spec = EventSpec("evt-regional", distance_km=350, magnitude=5.0, duration_s=240, seed=22)
    return generate_event(spec)


@pytest.fixture(scope="module")
def noise_event():
    spec = EventSpec(
        "evt-noise", distance_km=0, magnitude=0, kind="noise",
        duration_s=120, seed=33, spike_count=3,
    )
    return generate_event(spec)


@pytest.fixture
def step_signal():
    """Sinyal buatan tangan: noise kecil lalu burst sinus mulai sampel 500."""
    rng = np.random.default_rng(0)
    x = 0.01 * rng.standard_normal(2000)
    t = np.arange(2000) / 100.0
    x[500:] += 1.0 * np.sin(2 * np.pi * 5 * t[500:])
    return x
