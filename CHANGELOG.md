# Changelog

## 1.0.0 — 2026-11-26

Rilis awal.

- Generator waveform sintetik 3 komponen (Z/N/E) deterministik:
  fase P/S dengan ground truth, noise berwarna + putih, spike,
  sampling rate konfigurabel.
- Preprocessing: demean, detrend, taper kosinus, bandpass
  Butterworth kausal 1–15 Hz.
- Picking P: STA/LTA rekursif (Allen 1978) + refinement AIC
  (Maeda 1985) + validasi SNR lokal. Picking S: STA/LTA energi
  horizontal dimulai ulang dari P + refinement AIC.
- Fitur: SNR, amplitudo puncak, durasi coda, frekuensi dominan,
  rasio amplitudo S/P.
- Jarak dari S−P (Vp 6,0 / Vs 3,46 km/s) dan magnitudo lokal
  edukasi ala Richter dengan titik acuan 1 mm @ 100 km → ML 3,0.
- Klasifikasi aturan: local / regional / noise / glitch.
- Batch multi-event → katalog CSV/JSON; laporan Markdown/HTML
  per event + plot waveform berpenanda P/S.
- CLI: `generate`, `analyze`, `batch`, `report`.
- 106 tes pytest; 3 skenario contoh dengan error pick P ≤0,017 dtk
  dan S ≤0,109 dtk terhadap ground truth.
