# Algoritma — seismic-waveform-analyzer

Dokumen ini menjelaskan setiap tahap pipeline beserta parameternya.
Semua parameter terpusat di `src/seismic_analyzer/config.py`.

## 1. Generator waveform sintetik (`generator.py`, `noise.py`)

- Sampling rate dan durasi konfigurabel (default 100 Hz).
- Waktu tiba: `tP = origin + D/Vp`, `tS = origin + D/Vs` dengan
  Vp = 6,0 km/s, Vs = 3,46 km/s.
- Tiap fase = noise putih terfilter bandpass (P: 2–12 Hz lokal /
  1,5–8 Hz regional; S: 1,5–9 / 1–6 Hz) × envelope
  `(1 − exp(−Δt/rise)) · exp(−Δt/decay)`, dinormalisasi puncak 1.
  Bobot komponen: P dominan Z (0,45), S dominan horizontal
  (N 0,85, E 0,70); coda sesudah S dengan decay lebih panjang.
- Amplitudo puncak horizontal diskalakan tepat ke model magnitudo
  `A(D) = 10^(ML−3)·(100/D)^1,5·exp(−(D−100)/500)` mm.
- Noise latar: campuran noise berwarna 1/f (domain frekuensi) dan
  putih; spike impulsif opsional. Semua acak dari seed tetap.

## 2. Preprocessing (`preprocess.py`)

demean → detrend linear → taper kosinus 5% → bandpass Butterworth
orde-4, 1–15 Hz, **kausal** (`sosfilt`). Alasan kausal: filter
fase-nol membocorkan energi onset ke waktu sebelumnya dan menggeser
pick AIC lebih awal 0,4–0,9 dtk pada benchmark sintetik proyek ini;
delay grup kausal hanya puluhan ms (lihat RESEARCH.md §5).

## 3. Deteksi & picking (`stalta.py`, `aic.py`, `picker.py`)

STA/LTA rekursif (Evans–Allen, seperti ObsPy):

    sta_i = csta·x_i² + (1−csta)·sta_{i−1}
    lta_i = clta·x_i² + (1−clta)·lta_{i−1},  CF = sta/lta, CF[:nlta]=0

- **P**: CF pada Z (STA 0,5 dtk, LTA 10 dtk), trigger on 3,5 / off 1,5.
  Tiap interval kandidat diperhalus AIC pada energi terhaluskan
  (moving average x² 0,1 dtk) di jendela −2/+3 dtk, lalu divalidasi
  rasio SNR lokal RMS(3 dtk sesudah)/RMS(5 dtk sebelum) ≥ 2,5.
  Kandidat pertama yang lolos diterima — menolak false trigger noise
  berwarna.
- **AIC** (Maeda 1985): `AIC(k) = k·log var(x[0:k]) + (N−k−1)·log var(x[k:N])`,
  pick = argmin. Variansi segmen dihitung O(N) via cumulative sum.
- **S**: CF pada energi horizontal `sqrt(N²+E²)` yang **dimulai ulang
  dari pick P** (STA 0,5 dtk, LTA 3 dtk, trigger on 3,0) agar baseline
  LTA adalah level coda P — tanpa ini onset P di horizontal ikut
  terdeteksi sebagai S. Refinement AIC pada envelope horizontal;
  fallback AIC langsung bila tidak ada trigger. S−P minimum 0,5 dtk.

## 4. Fitur (`features.py`)

- SNR: RMS Z 5 dtk sesudah P / RMS Z 5 dtk sebelum P.
- Amplitudo puncak: maks |N|,|E| terfilter sesudah P (mm).
- Durasi: dari P sampai RMS 1 dtk turun di bawah 2× RMS noise
  berkelanjutan 2 dtk.
- Frekuensi dominan: puncak spektrum FFT (jendela Hann) 10 dtk
  sesudah P.
- Rasio S/P: amplitudo horizontal 5 dtk sesudah S / amplitudo Z
  antara P dan S.

## 5. Jarak & magnitudo (`magnitude.py`)

- `D = (tS−tP) · Vp·Vs/(Vp−Vs)` = Δt × 8,173 km.
- `ML = log10(A) + 3 + 1,5·log10(D/100) + (D−100)/(500·ln 10)`,
  invers persis model amplitudo generator; titik acuan Richter
  1 mm @ 100 km → ML 3,0. Model edukasi, bukan kalibrasi jaringan.

## 6. Klasifikasi (`classify.py`)

Berurutan: tanpa pick P atau SNR < 3 → `noise`; durasi < 2 dtk →
`glitch`; jarak ≤ 100 km → `local`; selain itu `regional`. Untuk
kelas noise/glitch, jarak dan ML tidak dilaporkan (pick tidak
dipercaya).

## 7. Batch, katalog, laporan (`catalog.py`, `io.py`, `report.py`, `plotting.py`)

Waveform disimpan NPZ (data Z/N/E + ground truth JSON). Batch
menganalisis semua `*.npz` dalam direktori → katalog CSV/JSON +
ringkasan. Laporan per event: Markdown + HTML mandiri + plot PNG
3 komponen dengan penanda P/S (garis penuh = pick, putus-putus =
ground truth bila ada).
