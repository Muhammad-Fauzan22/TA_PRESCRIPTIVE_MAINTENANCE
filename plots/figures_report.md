# Laporan Generasi Gambar Skripsi

Berikut adalah daftar gambar yang telah berhasil dibuat secara otomatis di folder `plots/`:

## BAB 1 - PENDAHULUAN
- `Gambar_1_1_Diagram_Alir_JTB.png`: Diagram alir proses gas dan posisi pompa.
- `Gambar_1_3_Frekuensi_Kerusakan.png`: Grafik batang jumlah kegagalan per bulan.
- `Gambar_1_4_Timeline_Kegagalan.png`: Timeline operasi dan periode downtime.

## BAB 2 - TINJAUAN PUSTAKA
- `Gambar_2_2_Kurva_Karakteristik.png`: Kurva Head vs Flow pompa sentrifugal.
- `Gambar_2_4_Affinity_Laws.png`: Grafik hukum afinitas (Q, H, P terhadap N).
- `Gambar_2_8_ISO_10816.png`: Diagram zona batas getaran ISO.
- `Gambar_2_9_PF_Curve.png`: Kurva P-F degradasi.
- `Gambar_2_10_Fishbone.png`: Diagram sebab-akibat (Ishikawa).
- `Gambar_2_11_LSTM_Cell.png`: Skematik sel LSTM.

## BAB 3 - METODOLOGI
- `Gambar_3_1_Flowchart_Penelitian.png`: Diagram alir tahapan penelitian.
- `Gambar_3_4_Sinyal_Getaran_Time.png`: Plot time-domain sinyal getaran.
- `Gambar_3_5_FFT_Normal.png`: Spektrum frekuensi kondisi normal.
- `Gambar_3_6_FFT_BPFO.png`: Spektrum frekuensi kondisi bearing fault.
- `Gambar_3_12_Windowing_LSTM.png`: Ilustrasi proses windowing data.

## BAB 4 - HASIL DAN PEMBAHASAN
- `Gambar_4_1_Tren_Parameter_Utama.png`: Tren Flow, Pressure, dan Vibrasi (2024).
- `Gambar_4_3_Tren_TDH.png`: Tren Total Dynamic Head.
- `Gambar_4_5_Tren_NPSH.png`: Tren NPSH Margin (deteksi kavitasi).
- `Gambar_4_6_Heatmap_Korelasi.png`: Matriks korelasi antar variabel.

**Catatan:**
- Gambar dihasilkan menggunakan script `plots/generate_all_figures.py`.
- Beberapa gambar yang membutuhkan model *fully trained* (seperti Confusion Matrix final) akan digenerate atau diperbarui otomatis setelah training selesai.
