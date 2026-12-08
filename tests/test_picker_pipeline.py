"""Tes picker & pipeline end-to-end terhadap ground truth generator."""

import pytest

from seismic_analyzer.generator import EventSpec, generate_event
from seismic_analyzer.pipeline import analyze_waveform


def test_local_p_pick_accuracy(local_event):
    result = analyze_waveform(local_event)
    gt = local_event.ground_truth
    assert result.p_time_s is not None
    assert abs(result.p_time_s - gt["p_time_s"]) < 0.2


def test_local_s_pick_accuracy(local_event):
    result = analyze_waveform(local_event)
    gt = local_event.ground_truth
    assert result.s_time_s is not None
    assert abs(result.s_time_s - gt["s_time_s"]) < 0.3


def test_local_distance_accuracy(local_event):
    result = analyze_waveform(local_event)
    assert result.distance_km == pytest.approx(40.0, abs=3.0)


def test_local_magnitude_accuracy(local_event):
    result = analyze_waveform(local_event)
    assert result.magnitude_ml == pytest.approx(3.2, abs=0.3)


def test_local_classification(local_event):
    assert analyze_waveform(local_event).classification == "local"


def test_regional_p_pick_accuracy(regional_event):
    result = analyze_waveform(regional_event)
    gt = regional_event.ground_truth
    assert abs(result.p_time_s - gt["p_time_s"]) < 0.2


def test_regional_s_pick_accuracy(regional_event):
    result = analyze_waveform(regional_event)
    gt = regional_event.ground_truth
    assert abs(result.s_time_s - gt["s_time_s"]) < 0.5


def test_regional_distance_accuracy(regional_event):
    result = analyze_waveform(regional_event)
    assert result.distance_km == pytest.approx(350.0, abs=15.0)


def test_regional_magnitude_accuracy(regional_event):
    result = analyze_waveform(regional_event)
    assert result.magnitude_ml == pytest.approx(5.0, abs=0.3)


def test_regional_classification(regional_event):
    assert analyze_waveform(regional_event).classification == "regional"


def test_noise_classified_noise_like(noise_event):
    result = analyze_waveform(noise_event)
    assert result.classification in ("noise", "glitch")
    assert result.distance_km is None
    assert result.magnitude_ml is None


def test_sp_time_consistency(local_event):
    result = analyze_waveform(local_event)
    assert result.sp_time_s == pytest.approx(result.s_time_s - result.p_time_s)
    assert result.sp_time_s > 0


def test_snr_high_for_clean_event(local_event):
    assert analyze_waveform(local_event).snr > 10


def test_multiple_distances_recovered():
    for distance, magnitude, seed in [(25, 2.5, 7), (80, 3.8, 8), (200, 4.6, 9)]:
        spec = EventSpec(
            f"evt-{distance}", distance_km=distance, magnitude=magnitude,
            duration_s=180, seed=seed,
        )
        result = analyze_waveform(generate_event(spec))
        assert result.distance_km == pytest.approx(distance, abs=distance * 0.08 + 2)
        assert result.magnitude_ml == pytest.approx(magnitude, abs=0.35)


def test_higher_noise_still_picks():
    spec = EventSpec(
        "noisy", distance_km=60, magnitude=3.5, duration_s=150,
        noise_level_mm=0.05, seed=17,
    )
    wf = generate_event(spec)
    result = analyze_waveform(wf)
    assert result.p_time_s is not None
    assert abs(result.p_time_s - wf.ground_truth["p_time_s"]) < 0.5


def test_result_to_dict_keys(local_event):
    result = analyze_waveform(local_event)
    keys = set(result.to_dict().keys())
    assert {"event_id", "classification", "p_time_s", "distance_km",
            "magnitude_ml", "snr"} <= keys
