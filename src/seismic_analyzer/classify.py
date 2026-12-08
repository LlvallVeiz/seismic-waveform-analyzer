"""Klasifikasi event berbasis aturan terdokumentasi.

Aturan (dievaluasi berurutan, ambang di config.ClassifyConfig):

1. Tanpa pick P valid, atau SNR < min_snr  -> "noise"
2. Durasi sinyal < glitch_max_duration_s   -> "glitch"
   (spike impulsif memicu trigger singkat tanpa coda gempa)
3. Jarak estimasi <= local_max_distance_km -> "local"
4. Selain itu                              -> "regional"

Label gabungan untuk katalog: "noise" dan "glitch" keduanya dilaporkan
apa adanya; ringkasan katalog mengelompokkannya sebagai noise-glitch.
Aturan ini sengaja sederhana dan transparan — bukan pengganti
klasifikasi jaringan nyata.
"""

from __future__ import annotations

from .config import DEFAULT_CLASSIFY, ClassifyConfig

LABELS = ("local", "regional", "noise", "glitch")


def classify_event(
    has_pick: bool,
    snr: float,
    duration_s: float,
    distance_km: float | None,
    config: ClassifyConfig = DEFAULT_CLASSIFY,
) -> str:
    """Klasifikasikan event dari fitur terukur."""
    if not has_pick or snr < config.min_snr:
        return "noise"
    if duration_s < config.glitch_max_duration_s:
        return "glitch"
    if distance_km is not None and distance_km <= config.local_max_distance_km:
        return "local"
    return "regional"


def is_noise_like(label: str) -> bool:
    """True bila label termasuk kelompok noise-glitch."""
    return label in ("noise", "glitch")
