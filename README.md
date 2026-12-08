# seismic-waveform-analyzer

Sistem deteksi fase seismik end-to-end: generator waveform sintetik
3 komponen dengan ground truth → preprocessing → deteksi fase
(STA/LTA rekursif + refinement AIC) → pengukuran fitur → estimasi
jarak dari S−P dan magnitudo lokal edukasi ala Richter →
klasifikasi event → katalog batch dan laporan Markdown/HTML + plot.

Dibangun sebagai proyek riset edukasi: semua angka contoh berasal
dari run beneran pada data sintetik yang ground truth-nya diketahui,
sehingga akurasi picking terukur, bukan diklaim.

## Latar belakang

Deteksi onset P/S otomatis klasik memakai rasio STA/LTA (Allen
1978) yang diperhalus post-picker (Baer & Kradolfer 1987; AIC
Maeda 1985). Jarak satu stasiun dapat diperkirakan dari selisih
S−P dengan model kecepatan kerak (Vp/Vs ≈ 1,73, diagram Wadati),
dan ukuran gempa lokal dinyatakan sebagai ML Richter (1935) dari
log amplitudo maksimum terkoreksi jarak. Ringkasan riset dan
referensi lengkap: [docs/RESEARCH.md](docs/RESEARCH.md); detail
algoritma: [docs/ALGORITHMS.md](docs/ALGORITHMS.md).

## Hasil contoh (run nyata)

Dari `examples/run_examples.py` (detail: `examples/RESULTS.md`):

| skenario | kelas | error P (dtk) | error S (dtk) | jarak est/benar (km) | ML est/benar |
|---|---|---|---|---|---|
| local-clean | local | -0,017 | 0,109 | 41,0/40 | 3,16/3,2 |
| regional-far | regional | -0,013 | -0,026 | 349,9/350 | 5,05/5,0 |
| noise-glitch | noise | - | - | - | - |

Katalog batch 8 waveform: 3 local, 3 regional, 2 noise; rentang
jarak estimasi 26,6–600,1 km dan ML 2,52–5,77. Tes: **106 tes
pytest lolos** (generator ground truth, filter, STA/LTA & AIC pada
sinyal buatan tangan, jarak/ML hitung tangan, klasifikasi, katalog,
CLI smoke, pipeline end-to-end).

## Struktur proyek

```
src/seismic_analyzer/
  config.py       model kecepatan, model ML, parameter picker/klasifikasi
  generator.py    waveform sintetik Z/N/E + ground truth (seed tetap)
  noise.py        noise putih/berwarna 1/f, spike
  preprocess.py   demean, detrend, taper, bandpass Butterworth kausal
  stalta.py       STA/LTA rekursif & klasik, trigger on/off hysteresis
  aic.py          fungsi AIC Maeda & refinement pick
  picker.py       picking P (STA/LTA+AIC+SNR gate) dan S (horizontal)
  features.py     SNR, amplitudo, durasi coda, frekuensi dominan, rasio S/P
  magnitude.py    jarak S-P, model amplitudo & estimator ML edukasi
  classify.py     aturan local/regional/noise/glitch terdokumentasi
  pipeline.py     analisis satu event end-to-end
  io.py           waveform NPZ, katalog CSV/JSON
  catalog.py      batch & ringkasan katalog
  report.py       laporan Markdown/HTML per event & ringkasan
  plotting.py     plot waveform + penanda P/S, plot STA/LTA
  cli.py          subcommands generate/analyze/batch/report
tests/            106 tes pytest
examples/         3 skenario JSON, run_examples.py, RESULTS.md, output/
docs/             RESEARCH.md (sumber nyata), ALGORITHMS.md
```

## Cara jalan

Butuh Python ≥3.10, numpy, scipy, matplotlib (pytest untuk tes).

```bash
pip install -r requirements.txt

# 1) buat waveform dari skenario
PYTHONPATH=src python -m seismic_analyzer generate examples/scenarios/local-clean.json --out /tmp/waves

# 2) analisis satu waveform (+ laporan & plot)
PYTHONPATH=src python -m seismic_analyzer analyze /tmp/waves/local-clean.npz --out /tmp/reports

# 3) batch -> katalog CSV/JSON
PYTHONPATH=src python -m seismic_analyzer batch /tmp/waves --out /tmp/catalog

# 4) laporan semua event + ringkasan katalog
PYTHONPATH=src python -m seismic_analyzer report /tmp/waves --out /tmp/reports

# contoh lengkap + RESULTS.md
python examples/run_examples.py

# tes
python -m pytest
```

Atau instal sebagai paket: `pip install .` lalu perintah
`seismic-analyzer ...` tersedia.

## Keputusan desain

- **Filter kausal, bukan fase-nol.** Pada benchmark sintetik proyek
  ini, `sosfiltfilt` menggeser pick AIC lebih awal 0,4–0,9 dtk
  (kebocoran akausal); filter kausal memberi error P ≤0,03 dtk.
- **SNR gate pada kandidat trigger P.** Noise berwarna memicu
  false trigger STA/LTA; kandidat hanya diterima bila RMS sesudah
  pick ≥2,5× RMS sebelum pick.
- **S-picker dimulai ulang dari P.** STA/LTA horizontal dengan
  baseline coda P mencegah onset P terdeteksi sebagai S.
- **Model ML konsisten internal.** Generator dan estimator memakai
  model amplitudo yang sama dengan titik acuan Richter
  (1 mm @ 100 km → ML 3,0), sehingga error ML terukur murni dari
  picking/filter — dan jelas dilabeli model edukasi, bukan
  kalibrasi jaringan nyata.

## Keterbatasan & pengembangan

- Data hanya sintetik (format NPZ sendiri); belum membaca
  MiniSEED/SAC atau data jaringan nyata (ObsPy adalah jalur
  integrasi alami berikutnya).
- Model kecepatan satu lapis homogen; tidak ada lokalisasi
  multi-stasiun, kedalaman, atau koreksi stasiun.
- ML edukasi satu stasiun; bukan ML regional terkalibrasi dan
  bukan Mw.
- Picker klasik (STA/LTA+AIC); picker berbasis deep learning
  (mis. PhaseNet/EQTransformer) di luar cakupan.
- Klasifikasi berbasis aturan sederhana; ambang terdokumentasi
  di `config.py` dan dapat disetel.

## Lisensi

MIT — lihat [LICENSE](LICENSE).
