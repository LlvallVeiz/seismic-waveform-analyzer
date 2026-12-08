# Riset latar — seismic-waveform-analyzer

Dokumen ini merangkum sumber nyata yang menjadi dasar desain proyek.
Setiap klaim teknis di README/kode dapat ditelusuri ke referensi di
bawah. Proyek ini adalah alat edukasi/riset pada data sintetik; ia
bukan pengganti perangkat lunak jaringan seismik operasional.

## 1. Deteksi fase dengan STA/LTA

Deteksi onset gelombang seismik secara otomatis klasik membandingkan
rata-rata jangka pendek (STA) dengan rata-rata jangka panjang (LTA)
dari amplitudo/energi trace; rasio yang melonjak menandai kedatangan
fase. Allen (1978) mempresentasikan program deteksi dan penentuan
waktu gempa dari satu trace yang bekerja on-line dan cukup sederhana
untuk mikroprosesor lapangan; dalam uji pita analog, program itu
mengidentifikasi dan menentukan waktu sekitar 70% event yang biasa
ditentukan jaringan, dengan ketepatan 0,05 detik. Formulasi rekursif
STA/LTA (pembaruan eksponensial STA dan LTA dari kuadrat trace, dengan
periode pemanasan LTA) adalah bentuk yang dipakai luas, termasuk di
ObsPy (`obspy.signal.trigger.recursive_sta_lta`), dan bentuk itulah
yang diimplementasikan proyek ini (`stalta.py`), mengikuti pseudocode
versi Python ObsPy.

Trigger dinyatakan saat rasio melewati ambang atas (on) dan berakhir
saat turun di bawah ambang bawah (off); hysteresis on/off ini pola
standar untuk menghindari trigger bergetar.

## 2. Refinement pick: Baer–Kradolfer dan AIC

Trigger STA/LTA terlambat terhadap onset sebenarnya (STA butuh waktu
untuk naik), sehingga praktik operasional memakai "post-picker" untuk
memperhalus waktu tiba. Picker Baer & Kradolfer (1987) adalah
post-picker klasik: ia memodifikasi fungsi envelope Allen dan memakai
ambang dinamis; picker ini masih menjadi post-picker standar di
beberapa jaringan (mis. modul scautopick SeisComP3 memakai STA/LTA
lalu Baer–Kradolfer, dengan bandpass Butterworth orde-4 5–20 Hz untuk
trigger P lokal–regional). Proyek ini memakai pendekatan refinement
yang berbeda namun sekeluarga: Akaike Information Criterion (AIC)
Maeda (1985), di mana onset adalah titik yang meminimalkan
`k·log var(x[0:k]) + (N−k−1)·log var(x[k:N])` — titik pemisah terbaik
antara segmen noise dan segmen sinyal. Pendekatan AIC (termasuk
varian AR-AIC) terbukti akurat dalam literatur picking; Sleeman &
van Eck (1999) melaporkan picker AR-AIC mendeteksi 71% onset P dengan
SNR di atas 1 dengan selisih rata-rata 0,1 detik terhadap pick manual,
dibandingkan picker Baer–Kradolfer yang mendeteksi kurang dari 41%
dengan selisih rata-rata 0,3 detik pada dataset yang sama. Proyek ini
menerapkan AIC pada energi terhaluskan di jendela sekitar trigger.

## 3. Jarak dari selisih S−P dan rasio Vp/Vs

Untuk medium homogen dengan lintasan lurus yang sama, tP = D/Vp dan
tS = D/Vs, sehingga D = (tS−tP)·Vp·Vs/(Vp−Vs). Rasio Vp/Vs ≈ 1,73
adalah nilai klasik untuk kerak atas (medium Poisson ν = 0,25 memberi
Vp/Vs = √3 ≈ 1,732) dan diperoleh Wadati dari diagram yang memplot
tS−tP terhadap tP (kemiringan Vp/Vs − 1). Proyek ini memakai
Vp = 6,0 km/s dan Vs = 3,46 km/s (Vp/Vs = 1,734), sehingga
D ≈ 8,17 km per detik S−P. Ini penyederhanaan edukasi: aplikasi nyata
memakai kurva waktu tempuh regional yang memperhitungkan kedalaman,
pelapisan, dan refraksi.

## 4. Magnitudo lokal (Richter) dan batasannya

Skala magnitudo lokal ML diperkenalkan Richter (1935) untuk gempa
California Selatan: ML = log10(A) − log10(A0(δ)), dengan A amplitudo
maksimum seismograf Wood–Anderson dan A0 koreksi jarak empiris.
Definisi acuannya: gempa ML 3,0 menghasilkan amplitudo maksimum 1 mm
pada jarak 100 km. Gutenberg & Richter (1942) mengembangkan hubungan
magnitudo–energi dan perluasan skala ini. USGS mencatat ML adalah
skala yang paling dekat dengan magnitudo Richter asli dan ditentukan
dari amplitudo gelombang yang direkam dalam jarak sekitar 350 mil,
sementara magnitudo momen (Mw) kini menjadi acuan untuk gempa besar
karena lebih andal di seluruh rentang ukuran. Model ML proyek ini
sengaja edukasi dan konsisten internal:

    A(D) = 10^(ML−3) · (100/D)^1,5 · exp(−(D−100)/500)   [mm, D dalam km]

dengan titik acuan Richter (1 mm @ 100 km → ML 3,0), penyebaran
geometrik berpangkat 1,5, dan redaman eksponensial berskala 500 km.
Estimatornya adalah invers persis model tersebut. Ia BUKAN kalibrasi
jaringan nyata: kalibrasi ML nyata bersifat regional (fungsi A0
bergantung geologi setempat) dan memakai respons instrumen
Wood–Anderson yang sesungguhnya.

## 5. Preprocessing

Bandpass Butterworth sebelum picking adalah praktik standar (mis.
SeisComP3 memakai bandpass orde-4 untuk trigger). Proyek ini memakai
filter kausal (bukan fase-nol) karena pada benchmark sintetik proyek
ini filter fase-nol (sosfiltfilt) menggeser pick AIC lebih awal
0,4–0,9 detik akibat kebocoran energi akausal, sedangkan delay grup
filter kausal pada pita 1–15 Hz hanya puluhan milidetik — terukur dari
error pick akhir ≤0,03 detik (P) pada contoh. Demean/detrend/taper
sebelum filter adalah langkah baku untuk menekan offset dan artefak
tepi.

## 6. Klasifikasi event

Klasifikasi lokal/regional/noise-glitch di proyek ini adalah aturan
transparan berbasis fitur (SNR, durasi sinyal, jarak estimasi),
bukan metode literatur tertentu; ambangnya didokumentasikan di
`classify.py` dan `config.py`. Batas lokal ≤100 km mengikuti
konvensi umum "lokal" untuk jarak hiposentral dekat; USGS menyebut
ML ditentukan dari rekaman dalam ~350 mil (~560 km), jadi batas
100 km di sini adalah pilihan edukasi yang lebih ketat, bukan
standar operasional.

## References

1. Allen, R. V. (1978). Automatic earthquake recognition and timing
   from single traces. Bulletin of the Seismological Society of
   America, 68(5), 1521–1532.
   https://pubs.geoscienceworld.org/bssa/article/68/5/1521/117847/Automatic-earthquake-recognition-and-timing-from
2. Baer, M., & Kradolfer, U. (1987). An automatic phase picker for
   local and teleseismic events. Bulletin of the Seismological
   Society of America, 77(4), 1437–1445. doi:10.1785/bssa0770041437
3. Sleeman, R., & van Eck, T. (1999). Robust automatic P-phase
   picking: an on-line implementation in the analysis of broadband
   seismogram recordings. Physics of the Earth and Planetary
   Interiors, 113, 265–275.
   https://www.sciencedirect.com/science/article/abs/pii/S0031920199000072
4. Küperkoch, L., et al. (2012). Automated P-onset determination.
   In: New Manual of Seismological Observatory Practice (NMSOP-2),
   Chapter 16, GFZ Potsdam. doi:10.2312/GFZ.NMSOP-2_ch16
   http://ebooks.gfz-potsdam.de/pubman/item/escidoc:43230:8/component/escidoc:61366/Chapter_16_rev1.pdf
5. ObsPy Development Team. obspy.signal.trigger — ObsPy 1.5.2
   documentation (recursive_sta_lta, trigger_onset).
   https://docs.obspy.org/archive/1.5.2/_modules/obspy/signal/trigger.html
6. Richter, C. F. (1935). An instrumental earthquake magnitude
   scale. Bulletin of the Seismological Society of America, 25(1),
   1–32. Ringkasan & formula ML = log10 A − log10 A0(δ):
   https://en.wikipedia.org/wiki/Richter_magnitude_scale
7. Gutenberg, B., & Richter, C. F. (1942). Earthquake magnitude,
   intensity, energy, and acceleration. Bulletin of the
   Seismological Society of America, 32(3), 163–191.
   https://jurnal.jumanji.workers.dev/host-https-authors.library.caltech.edu/47731/1/163.full.pdf
8. U.S. Geological Survey. Magnitude Types (Earthquake Hazards
   Program). https://www.usgs.gov/programs/earthquake-hazards/magnitude-types
9. U.S. Geological Survey. Moment magnitude, Richter scale — what
   are the different magnitude scales, and why are there so many?
   https://www.usgs.gov/faqs/moment-magnitude-richter-scale-what-are-different-magnitude-scales-and-why-are-there-so-many
10. Wadati, K. (1933). On the travel time of earthquake waves.
    Part II. Geophysical Magazine, 7, 101–111. (Diagram Wadati &
    metode S−P; rasio Vp/Vs ≈ 1,73 di kerak atas juga dilaporkan
    dalam: On the Velocity Ratio of Seismic Waves of P and S,
    https://www.jstage.jst.go.jp/article/jmsj1923/10/9/10_9_540/_article/-char/en)
