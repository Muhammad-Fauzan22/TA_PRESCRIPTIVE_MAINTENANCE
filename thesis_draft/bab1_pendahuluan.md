# BAB 1 PENDAHULUAN

## 1.1 Latar Belakang
Industri proses modern sangat bergantung pada peralatan berputar seperti pompa sentrifugal. Kegagalan tak terduga pada pompa kritis, seperti *Amine Reflux Pump* (P-9011B), dapat menyebabkan kerugian produksi yang signifikan dan risiko keselamatan. Pendekatan perawatan tradisional, seperti *Time-Based Maintenance* (TBM) atau *Corrective Maintenance*, seringkali tidak efisien. TBM dapat menyebabkan penggantian komponen yang masih layak (over-maintenance), sedangkan Corrective Maintenance berpotensi menyebabkan kerusakan katastropik.

*Predictive Maintenance* (PdM) berbasis data menawarkan solusi dengan memantau kondisi mesin secara *real-time* untuk mendeteksi degradasi sebelum kegagalan terjadi. Namun, PdM hanya memberikan peringatan ("apa yang akan terjadi"). Untuk menutup siklus keandalan, diperlukan langkah lebih lanjut yaitu *Prescriptive Maintenance* (RxM), yang tidak hanya memprediksi kegagalan tetapi juga memberikan rekomendasi tindakan perbaikan spesifik ("apa yang harus dilakukan") untuk memitigasi risiko.

Penelitian ini mengusulkan pengembangan sistem *Prescriptive Maintenance* untuk pompa sentrifugal menggunakan pendekatan *Hybrid AI*, menggabungkan *Deep Learning* (LSTM) untuk deteksi anomali dan *Dynamic Failure Mode and Effect Analysis* (FMEA) untuk rekomendasi tindakan.

## 1.2 Rumusan Masalah
1. Bagaimana cara mendeteksi anomali pada pompa sentrifugal P-9011B secara dini menggunakan data historian dan getaran?
2. Bagaimana cara mengintegrasikan prediksi kerusakan dengan pengetahuan pakar (FMEA) untuk menghasilkan rekomendasi preskriptif yang dinamis?
3. Bagaimana kinerja model LSTM dalam mengklasifikasikan mode kegagalan (Bearing, Seal, Kavitasi)?

## 1.3 Tujuan Penelitian
1. Mengembangkan model *Long Short-Term Memory* (LSTM) untuk memprediksi kesehatan pompa dan mengklasifikasikan jenis kerusakan.
2. Merancang kerangka kerja *Dynamic FMEA* yang memperbarui tingkat risiko (*occurrence*) berdasarkan data real-time.
3. Membangun *dashboard* interaktif sebagai antarmuka sistem preskriptif bagi operator.

## 1.4 Batasan Masalah
1. Objek penelitian adalah pompa sentrifugal P-9011B.
2. Data yang digunakan adalah data sekunder (historian) dan data sintetis yang divalidasi secara fisika.
3. Mode kegagalan yang diteliti dibatasi pada: kerusakan bantalan (*bearing fault*), kebocoran seal mekanis (*seal leak*), dan kavitasi.

## 1.5 Manfaat Penelitian
1. Memberikan alat bantu pengambilan keputusan bagi tim maintenance untuk mencegah *unplanned shutdown*.
2. Meningkatkan keandalan dan ketersediaan peralatan kritis di pabrik.
3. Memberikan kontribusi ilmiah dalam penerapan *Hybrid AI* untuk pemeliharaan preskriptif.
