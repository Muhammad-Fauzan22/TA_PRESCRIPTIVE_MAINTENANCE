# BAB 3 METODOLOGI PENELITIAN

## 3.1 Diagram Alir Penelitian
(Gambar flowchart: Studi Literatur -> Pengumpulan Data -> Preprocessing -> Model Building -> Evaluasi -> Dashboard -> Kesimpulan)

## 3.2 Pengumpulan Data
Data diperoleh dari sistem PI Historian mencakup 8 parameter proses (Flow, Pressure, Temp, Vibration, dll.) selama periode 1 tahun (2024).

## 3.3 Pengolahan Data (Feature Engineering)
- Perhitungan Head, Efisiensi, NPSH Margin.
- Normalisasi (MinMax Scaling).
- Windowing (Lookback 96 langkah waktu = 24 jam).

## 3.4 Pengembangan Model LSTM
Arsitektur model:
- Input Layer
- LSTM (64 units)
- Dropout (0.2)
- Dense Layer
- Output (Softmax)

## 3.5 Perancangan Dynamic FMEA
Kalkulasi ulang nilai Occurrence (O) berdasarkan probabilitas prediksi model AI.
$$ RPN_{dyn} = S \times O_{dyn} \times D $$

## 3.6 Pengembangan Dashboard
Implementasi menggunakan Streamlit untuk visualisasi real-time.
