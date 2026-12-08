"""Tes generator waveform sintetik & ground truth."""

import numpy as np
import pytest

from seismic_analyzer.generator import COMPONENTS, EventSpec, generate_event
from seismic_analyzer.magnitude import amplitude_for_magnitude_mm, sp_time_s


def test_components_present(local_event):
    assert set(local_event.data.keys()) == set(COMPONENTS)
    lengths = {len(v) for v in local_event.data.values()}
    assert len(lengths) == 1


def test_sample_count_from_duration_and_fs():
    spec = EventSpec("t", distance_km=30, magnitude=3.0, duration_s=60, sampling_rate_hz=50)
    wf = generate_event(spec)
    assert wf.n_samples == 3000
    assert wf.duration_s == pytest.approx(60.0)


def test_deterministic_same_seed():
    spec = EventSpec("t", distance_km=30, magnitude=3.0, seed=123)
    a = generate_event(spec)
    b = generate_event(spec)
    for comp in COMPONENTS:
        assert np.array_equal(a.data[comp], b.data[comp])


def test_different_seed_differs():
    a = generate_event(EventSpec("t", distance_km=30, magnitude=3.0, seed=1))
    b = generate_event(EventSpec("t", distance_km=30, magnitude=3.0, seed=2))
    assert not np.array_equal(a.data["Z"], b.data["Z"])


def test_ground_truth_times(local_event):
    gt = local_event.ground_truth
    # origin 20 dtk, D=40: tP = 20 + 40/6, tS = 20 + 40/3.46
    assert gt["p_time_s"] == pytest.approx(20 + 40 / 6.0)
    assert gt["s_time_s"] == pytest.approx(20 + 40 / 3.46)
    assert gt["sp_time_s"] == pytest.approx(sp_time_s(40.0))
    assert gt["s_time_s"] > gt["p_time_s"]


def test_ground_truth_peak_amplitude_matches_model(local_event):
    gt = local_event.ground_truth
    expected = amplitude_for_magnitude_mm(3.2, 40.0)
    assert gt["peak_amplitude_mm"] == pytest.approx(expected)
    horiz_peak = max(
        float(np.max(np.abs(local_event.data["N"]))),
        float(np.max(np.abs(local_event.data["E"]))),
    )
    assert horiz_peak == pytest.approx(expected, rel=1e-9)


def test_signal_absent_before_p(local_event):
    gt = local_event.ground_truth
    fs = local_event.sampling_rate_hz
    pre = local_event.data["Z"][: int((gt["p_time_s"] - 2) * fs)]
    post = local_event.data["Z"][int(gt["p_time_s"] * fs): int((gt["p_time_s"] + 5) * fs)]
    assert np.sqrt(np.mean(post**2)) > 20 * np.sqrt(np.mean(pre**2))


def test_s_amplitude_exceeds_p_on_horizontals(local_event):
    gt = local_event.ground_truth
    fs = local_event.sampling_rate_hz
    n_trace = local_event.data["N"]
    p_seg = n_trace[int(gt["p_time_s"] * fs): int(gt["s_time_s"] * fs)]
    s_seg = n_trace[int(gt["s_time_s"] * fs): int((gt["s_time_s"] + 5) * fs)]
    assert np.max(np.abs(s_seg)) > np.max(np.abs(p_seg))


def test_noise_kind_has_no_phases(noise_event):
    gt = noise_event.ground_truth
    assert gt["p_time_s"] is None
    assert gt["s_time_s"] is None
    assert gt["magnitude"] is None


def test_noise_level_scales_rms():
    quiet = generate_event(EventSpec(
        "q", distance_km=0, magnitude=0, kind="noise", noise_level_mm=0.001, seed=5))
    loud = generate_event(EventSpec(
        "l", distance_km=0, magnitude=0, kind="noise", noise_level_mm=0.01, seed=5))
    rms_q = np.sqrt(np.mean(quiet.data["Z"]**2))
    rms_l = np.sqrt(np.mean(loud.data["Z"]**2))
    assert rms_l == pytest.approx(10 * rms_q, rel=0.05)


def test_spikes_increase_peak():
    base = generate_event(EventSpec(
        "b", distance_km=0, magnitude=0, kind="noise", seed=5, spike_count=0))
    spiked = generate_event(EventSpec(
        "s", distance_km=0, magnitude=0, kind="noise", seed=5,
        spike_count=5, spike_amplitude_mm=0.5))
    assert np.max(np.abs(spiked.data["Z"])) > np.max(np.abs(base.data["Z"]))


def test_s_outside_duration_rejected():
    spec = EventSpec("t", distance_km=600, magnitude=5.0, duration_s=60)
    with pytest.raises(ValueError):
        generate_event(spec)


def test_invalid_kind_rejected():
    with pytest.raises(ValueError):
        generate_event(EventSpec("t", distance_km=10, magnitude=3.0, kind="quake"))


def test_invalid_sampling_rate_rejected():
    with pytest.raises(ValueError):
        generate_event(EventSpec("t", distance_km=10, magnitude=3.0, sampling_rate_hz=0))
