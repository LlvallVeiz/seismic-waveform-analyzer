# Hasil contoh (run nyata)

Angka di bawah dihasilkan `examples/run_examples.py` dari run beneran;
ground truth berasal dari generator (seed tetap per skenario).

## Tiga skenario utama

| skenario | kelas | error P (dtk) | error S (dtk) | jarak est/benar (km) | ML est/benar | SNR | durasi (dtk) |
|---|---|---|---|---|---|---|---|
| local-clean | local | -0.017 | 0.109 | 41.0/40 | 3.16/3.2 | 1486.5 | 90.1 |
| regional-far | regional | -0.013 | -0.026 | 349.9/350 | 5.05/5.0 | 3420.4 | 161.7 |
| noise-glitch | noise | - | - | - | - | 0.0 | 0.0 |

## Katalog batch (8 waveform)

- Total event: 8
- Per kelas: {'local': 3, 'noise': 2, 'regional': 3}
- Rentang ML estimasi: 2.52 .. 5.77
- Rentang jarak estimasi: 26.6 .. 600.1 km

| event | stasiun | kelas | jarak (km) | ML |
|---|---|---|---|---|
| batch-local-25km | STA01 | local | 26.6 | 2.52 |
| batch-local-80km | STA02 | local | 80.6 | 3.78 |
| batch-noise | STA03 | noise | - | - |
| batch-regional-200km | STA03 | regional | 200.2 | 4.59 |
| batch-regional-600km | STA02 | regional | 600.1 | 5.77 |
| local-clean | STA01 | local | 41.0 | 3.16 |
| noise-glitch | STA01 | noise | - | - |
| regional-far | STA02 | regional | 349.9 | 5.05 |

Output lengkap: `examples/output/catalog.csv`, `catalog.json`,
`catalog-summary.md`, laporan per event + plot di `examples/output/reports/`.
