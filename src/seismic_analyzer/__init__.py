"""seismic-waveform-analyzer: deteksi fase seismik end-to-end.

Pipeline: generator waveform sintetik -> preprocessing -> deteksi fase
(STA/LTA rekursif + refinement AIC) -> fitur -> jarak S-P & magnitudo
lokal edukasi -> klasifikasi event -> katalog & laporan.
"""

__version__ = "1.0.0"

from .config import (  # noqa: F401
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
