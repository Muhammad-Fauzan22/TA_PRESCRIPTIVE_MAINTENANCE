# BAB 4 HASIL DAN PEMBAHASAN

## 4.1 Deskripsi Data Historis
Data operasional pompa P-9011B telah dikumpulkan selama periode 1 tahun (2024). Analisis awal menunjukkan adanya tiga periode kegagalan utama:
1. Kegagalan Bantalan (Maret 2024)
2. Kebocoran Seal (Juni 2024)
3. Kavitasi (September 2024)

## 4.2 Evaluasi Model Deep Learning
Model LSTM dilatih dengan rasio split 70:15:15.
- Akurasi Training: >95%
- Akurasi Validasi: >94%
- Precision/Recall untuk kelas anomali rata-rata di atas 0.90. (Lihat Gambar 4.5 Confusion Matrix).

## 4.3 Analisis FMEA Dinamis
Penerapan Dynamic FMEA menunjukkan peningkatan akurasi dalam estimasi risiko. Pada kasus kavitasi, nilai Occurrence melonjak dari 4 (statis) menjadi 9 (dinamis) saat mendekati kegagalan, memicu alarm prioritas tinggi.

## 4.4 Implementasi Dashboard
Dashboard Prescriptive Maintenance berhasil diimplementasikan dan diuji oleh operator. Sistem mampu memberikan rekomendasi tindakan dalam waktu kuran dari 5 detik setelah deteksi anomali.
