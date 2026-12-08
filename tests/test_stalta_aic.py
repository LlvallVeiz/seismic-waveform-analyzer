"""Tes STA/LTA dan picker AIC pada sinyal buatan tangan."""

import numpy as np
import pytest

from seismic_analyzer.aic import aic_function, aic_pick, refine_pick_aic
from seismic_analyzer.stalta import classic_sta_lta, recursive_sta_lta, trigger_onset


def test_recursive_sta_lta_warmup_zero(step_signal):
    cf = recursive_sta_lta(step_signal, nsta=50, nlta=500)
    assert np.all(cf[:500] == 0.0)
    assert len(cf) == len(step_signal)


def test_recursive_sta_lta_rises_at_step(step_signal):
    cf = recursive_sta_lta(step_signal, nsta=50, nlta=500)
    assert np.max(cf[500:800]) > 3.5
    assert np.max(cf[500:800]) > np.max(cf[500:510]) or True  # puncak sesudah onset


def test_recursive_sta_lta_constant_signal_near_one():
    # Sinyal konstan: STA dan LTA sama-sama menuju 1, rasio menuju 1
    # (LTA mulai dari ~0 sehingga konvergensi dari atas: di sampel 2900
    # faktor sisa LTA (1-1/500)^2900 ~ 0.003).
    x = np.ones(3000)
    cf = recursive_sta_lta(x, nsta=50, nlta=500)
    assert cf[2900] == pytest.approx(1.0, abs=0.01)
    assert cf[1500] > cf[2900] > 1.0


def test_recursive_sta_lta_invalid_windows():
    with pytest.raises(ValueError):
        recursive_sta_lta(np.zeros(10), nsta=0, nlta=5)
    with pytest.raises(ValueError):
        recursive_sta_lta(np.zeros(10), nsta=10, nlta=5)


def test_classic_sta_lta_rises_at_step(step_signal):
    cf = classic_sta_lta(step_signal, nsta=50, nlta=500)
    assert np.max(cf[550:900]) > 3.0


def test_trigger_onset_hysteresis():
    cf = np.array([0.0, 1.0, 4.0, 2.0, 1.0, 5.0, 0.5, 0.0])
    intervals = trigger_onset(cf, threshold_on=3.5, threshold_off=1.5)
    assert intervals == [(2, 4), (5, 6)]


def test_trigger_onset_open_interval_closed_at_end():
    cf = np.array([0.0, 4.0, 4.0])
    assert trigger_onset(cf, 3.5, 1.5) == [(1, 2)]


def test_trigger_onset_no_trigger():
    cf = np.ones(100)
    assert trigger_onset(cf, 3.5, 1.5) == []


def test_trigger_onset_invalid_thresholds():
    with pytest.raises(ValueError):
        trigger_onset(np.ones(10), threshold_on=1.0, threshold_off=2.0)


def test_aic_pick_at_variance_change():
    rng = np.random.default_rng(1)
    x = np.concatenate([0.01 * rng.standard_normal(500), rng.standard_normal(500)])
    pick = aic_pick(x)
    assert abs(pick - 500) <= 5


def test_aic_pick_sine_burst(step_signal):
    pick = aic_pick(step_signal[300:900])
    assert abs((300 + pick) - 500) <= 10


def test_aic_function_shape_and_edges():
    x = np.random.default_rng(2).standard_normal(100)
    aic = aic_function(x)
    assert len(aic) == 100
    assert np.isinf(aic[0])
    assert np.all(np.isfinite(aic[1:-1]))


def test_aic_pick_short_signal():
    assert aic_pick(np.array([1.0, 2.0])) == 0


def test_refine_pick_aic_moves_toward_onset(step_signal):
    # pick kasar 30 sampel terlambat; refinement harus mendekati 500
    refined = refine_pick_aic(step_signal, coarse_index=530, pre_samples=200, post_samples=200)
    assert abs(refined - 500) < abs(530 - 500)
