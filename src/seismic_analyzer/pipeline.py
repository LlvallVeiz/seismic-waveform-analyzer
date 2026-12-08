"""Pipeline analisis satu event: preprocess -> pick -> fitur -> jarak/ML -> kelas."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .classify import classify_event
from .config import (
    DEFAULT_CLASSIFY,
    DEFAULT_MAGNITUDE,
    DEFAULT_PICKER,
    DEFAULT_PREPROCESS,
    DEFAULT_VELOCITY,
    ClassifyConfig,
    MagnitudeModel,
    PickerConfig,
    PreprocessConfig,
    VelocityModel,
)
from .features import (
    dominant_frequency_hz,
    horizontal_peak_amplitude,
    rms,
    signal_duration_s,
    signal_to_noise_ratio,
    sp_amplitude_ratio,
)
from .generator import Waveform
from .magnitude import distance_from_sp_km, local_magnitude
from .picker import horizontal_energy, pick_phases
from .preprocess import preprocess_waveform


@dataclass
class AnalysisResult:
    """Hasil analisis satu event (siap masuk katalog)."""

    event_id: str
    station: str
    classification: str
    p_time_s: float | None
    s_time_s: float | None
    sp_time_s: float | None
    distance_km: float | None
    magnitude_ml: float | None
    peak_amplitude_mm: float
    snr: float
    duration_s: float
    dominant_frequency_hz: float
    sp_amplitude_ratio: float
    max_sta_lta: float
    n_triggers: int

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_waveform(
    waveform: Waveform,
    preprocess_config: PreprocessConfig = DEFAULT_PREPROCESS,
    picker_config: PickerConfig = DEFAULT_PICKER,
    velocity: VelocityModel = DEFAULT_VELOCITY,
    magnitude_model: MagnitudeModel = DEFAULT_MAGNITUDE,
    classify_config: ClassifyConfig = DEFAULT_CLASSIFY,
) -> AnalysisResult:
    """Jalankan pipeline penuh pada satu waveform."""
    fs = waveform.sampling_rate_hz
    processed = preprocess_waveform(waveform.data, fs, preprocess_config)
    picks = pick_phases(processed, fs, picker_config)

    if picks.p_time_s is None:
        return AnalysisResult(
            event_id=waveform.event_id,
            station=waveform.station,
            classification="noise",
            p_time_s=None,
            s_time_s=None,
            sp_time_s=None,
            distance_km=None,
            magnitude_ml=None,
            peak_amplitude_mm=horizontal_peak_amplitude(
                processed["N"], processed["E"], fs
            ),
            snr=0.0,
            duration_s=0.0,
            dominant_frequency_hz=0.0,
            sp_amplitude_ratio=0.0,
            max_sta_lta=picks.max_sta_lta,
            n_triggers=picks.n_triggers,
        )

    p_time = picks.p_time_s
    snr = signal_to_noise_ratio(processed["Z"], fs, p_time)
    noise_rms = rms(processed["Z"][: int(round(p_time * fs))]) or 1e-12
    duration = signal_duration_s(processed["Z"], fs, p_time, noise_rms)
    horiz = horizontal_energy(processed["N"], processed["E"])
    peak_amp = horizontal_peak_amplitude(processed["N"], processed["E"], fs, p_time)
    dom_freq = dominant_frequency_hz(
        processed["Z"], fs, p_time, min(waveform.duration_s, p_time + 10.0)
    )

    distance = None
    magnitude = None
    sp_ratio = 0.0
    if picks.sp_time_s is not None and picks.sp_time_s > 0:
        distance = distance_from_sp_km(picks.sp_time_s, velocity)
        if peak_amp > 0:
            magnitude = local_magnitude(peak_amp, distance, magnitude_model)
        sp_ratio = sp_amplitude_ratio(
            processed["Z"], horiz, fs, p_time, picks.s_time_s
        )

    label = classify_event(
        has_pick=True,
        snr=snr,
        duration_s=duration,
        distance_km=distance,
        config=classify_config,
    )
    if label in ("noise", "glitch"):
        # Pick tidak dipercaya: jarak/magnitudo tidak dilaporkan.
        distance = None
        magnitude = None

    return AnalysisResult(
        event_id=waveform.event_id,
        station=waveform.station,
        classification=label,
        p_time_s=p_time,
        s_time_s=picks.s_time_s,
        sp_time_s=picks.sp_time_s,
        distance_km=distance,
        magnitude_ml=magnitude,
        peak_amplitude_mm=peak_amp,
        snr=snr,
        duration_s=duration,
        dominant_frequency_hz=dom_freq,
        sp_amplitude_ratio=sp_ratio,
        max_sta_lta=picks.max_sta_lta,
        n_triggers=picks.n_triggers,
    )
