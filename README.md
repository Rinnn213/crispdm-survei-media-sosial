# Proyek CRISP-DM: Survei Media Sosial

Aplikasi klasifikasi untuk memperkirakan apakah responden membutuhkan aplikasi pengaturan waktu berdasarkan jawaban survei penggunaan media sosial.

## File utama
- `app.py`: aplikasi Streamlit.
- `Survei_Medsos.csv`: dataset yang digunakan untuk pelatihan model.
- `requirements.txt`: dependensi Python.
- `hasil_evaluasi.csv`: perbandingan model.
- `Laporan_CRISP_DM.pdf`: laporan proyek.

## Menjalankan di komputer
1. Install Python.
2. Buka terminal pada folder proyek.
3. Jalankan `pip install -r requirements.txt`.
4. Jalankan `streamlit run app.py`.

## Deploy ke Streamlit Community Cloud
1. Unggah seluruh file proyek ke repository GitHub publik.
2. Buka https://share.streamlit.io/ dan masuk dengan GitHub.
3. Buat aplikasi baru dari repository tersebut.
4. Pilih branch `main` dan file utama `app.py`.
5. Deploy.

## Catatan metodologi
Dataset terdiri dari 118 responden dan 17 kolom. Target adalah `Butuh_Aplikasi`. Fitur kategorik diimputasi dengan modus dan diubah menggunakan One-Hot Encoding. Fitur numerik diimputasi median dan distandardisasi. Evaluasi menggunakan stratified train-test split 80:20 dengan random state 42. Tuning Random Forest dilakukan dengan GridSearchCV 5-fold pada data latih.

Aplikasi melatih ulang model dengan parameter terbaik pada seluruh dataset saat pertama kali dijalankan. Hasil prediksi bersifat estimasi dan tidak boleh dianggap sebagai keputusan pasti.

**Privasi:** sebelum menjadikan repository publik, pastikan dataset tidak memuat nama, nomor telepon, alamat, email, atau informasi pribadi responden, serta penggunaannya telah mendapat izin yang diperlukan.
