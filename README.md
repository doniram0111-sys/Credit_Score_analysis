# 💳 Credit Score Classification — Customer Risk Segmentation

Proyek ini membangun model machine learning untuk mengklasifikasikan **skor kredit nasabah** ke dalam tiga kategori: **Good, Standard, dan Poor**, berdasarkan data finansial dan perilaku pembayaran. Dokumentasi ini disusun dengan format **STAR (Situation, Task, Action, Result)** untuk menggambarkan konteks bisnis, proses kerja, dan hasil yang dicapai.
---


# Sumber Data

**https://www.kaggle.com/datasets/parisrohan/credit-score-classification
---

## 📌 Situation (Latar Belakang)

Sebuah perusahaan **fintech multifinance** menerima ribuan pengajuan pinjaman setiap bulan, namun proses penilaian kredit (credit scoring) masih dilakukan secara manual oleh tim analis risiko. Proses ini lambat, tidak konsisten antar analis, dan rawan human error — terutama saat volume pengajuan meningkat tajam pada periode promo.

Selain itu, data nasabah yang masuk berasal dari berbagai sumber (formulir online, data biro kredit, riwayat transaksi) sehingga **kualitas data sangat kotor**: format angka tercampur simbol (`_`, `-`, koma), kolom durasi riwayat kredit ditulis dalam bentuk teks ("22 Years and 1 Months"), serta banyak nilai kosong dan outlier ekstrem (misalnya usia nasabah tertulis -500 atau 8000 tahun).

Manajemen risiko membutuhkan sistem yang dapat **mengklasifikasikan skor kredit nasabah secara otomatis dan konsisten**, agar tim analis dapat fokus pada kasus-kasus borderline yang membutuhkan judgement manusia.

---

## 🎯 Task (Tujuan Proyek)

1. Membersihkan dataset mentah (train & test) agar siap dipakai untuk pemodelan, tanpa merusak distribusi nilai numerik asli.
2. Menangani **missing value** secara cerdas menggunakan **KNN Imputer**, bukan sekadar drop baris atau isi dengan rata-rata.
3. Membangun dan membandingkan beberapa model klasifikasi machine learning untuk memprediksi `Credit_Score` (Good / Standard / Poor).
4. Memilih model terbaik berdasarkan akurasi, classification report, dan confusion matrix.
5. Mengidentifikasi fitur-fitur (variabel) yang paling berpengaruh terhadap skor kredit nasabah, sebagai insight tambahan untuk tim risiko.

---

## ⚙️ Action (Proses & Metodologi)

### 1. Data Cleaning Pipeline
Dibangun fungsi `clean_pipeline()` yang konsisten diterapkan baik untuk data train maupun test, dengan langkah-langkah:

- **Drop kolom identitas** yang tidak relevan untuk pemodelan: `ID`, `Customer_ID`, `Month`, `Name`, `SSN`.
- **Membersihkan kolom numerik bertipe string** (mis. `Annual_Income`, `Outstanding_Debt`, `Monthly_Balance`) dengan menghapus karakter non-numerik (selain titik dan minus) lalu mengonversinya ke tipe numerik.
- **Konversi `Credit_History_Age`** dari format teks ("X Years and Y Months") menjadi total bulan, menggunakan regex extraction.
- **Parsing `Type_of_Loan`** menjadi fitur dummy per jenis pinjaman (`Loan_Auto_Loan`, `Loan_Personal_Loan`, dll.) menggunakan one-hot encoding berbasis `get_dummies`.
- **Standarisasi kategori** pada `Payment_of_Min_Amount`, `Credit_Mix`, `Occupation`, dan `Payment_Behaviour` — nilai yang tidak valid (placeholder seperti `"_"` atau `"_______"`) diubah menjadi `NaN`.
- **Koreksi nilai negatif tidak masuk akal** pada kolom seperti `Num_Bank_Accounts`, `Interest_Rate`, `Delay_from_due_date`, dan validasi rentang usia (`Age` di luar 0–100 → `NaN`).
- **Encoding kategori** menggunakan `LabelEncoder` untuk seluruh kolom bertipe object (kecuali target).
- **Deteksi outlier berbasis IQR**: nilai di luar rentang `Q1 - 1.5*IQR` sampai `Q3 + 1.5*IQR` diubah menjadi `NaN` (bukan dihapus), agar baris data tidak hilang.

### 2. Penanganan Missing Value — KNN Imputer
Setelah outlier diubah menjadi `NaN`, seluruh fitur:

1. Diskalakan menggunakan `MinMaxScaler` (agar perhitungan jarak KNN tidak bias terhadap skala fitur tertentu).
2. Diimputasi menggunakan **`KNNImputer(n_neighbors=5)`** — nilai yang hilang diisi berdasarkan rata-rata 5 tetangga terdekat dalam ruang fitur yang sudah dinormalisasi.
3. Dikembalikan ke skala aslinya menggunakan `inverse_transform`.

Pendekatan ini dipilih karena mampu menangkap **hubungan antar fitur** (misalnya nasabah dengan profil pendapatan & utang yang mirip cenderung punya nilai yang mirip juga), sehingga lebih akurat dibanding imputasi sederhana (mean/median) dan tidak mengurangi jumlah data seperti pendekatan drop baris.

### 3. Modeling & Evaluasi
Tiga algoritma klasifikasi dilatih dan dibandingkan pada data yang telah dibersihkan:

| Model | Deskripsi |
|---|---|
| **Random Forest Classifier** | Ensemble berbasis bagging, `n_estimators=100` |
| **Gradient Boosting Classifier** | Ensemble berbasis boosting, `n_estimators=100` |
| **Logistic Regression** | Model linear sebagai baseline, `max_iter=1000` |

Data dibagi menjadi **80% train / 20% validation** (`train_test_split`, `random_state=42`), dan setiap model dievaluasi menggunakan **accuracy score**, **classification report**, serta **confusion matrix**.

---

## 📊 Result (Hasil & Insight)

### Perbandingan Performa Model

| Model | Akurasi Validasi |
|---|---|
| **Random Forest** 🏆 | **80.94%** |
| Gradient Boosting | 70.99% |
| Logistic Regression | ~52% |

**Random Forest terpilih sebagai model terbaik**, dengan confusion matrix sebagai berikut:

![Confusion Matrix](CM.png)

**Insight dari Confusion Matrix:**
- **Kelas Good** (3.527 data asli): 2.683 prediksi benar. Model hampir tidak pernah salah mengira nasabah *Good* sebagai *Poor* (hanya 14 kasus) — penting untuk menghindari penolakan calon nasabah baik secara keliru.
- **Kelas Poor** (5.874 data asli): 4.923 prediksi benar. Hanya 33 kasus yang salah dikira *Good* — krusial agar nasabah berisiko tinggi tidak lolos sebagai layak kredit.
- **Kelas Standard** (10.599 data asli): 8.614 prediksi benar, dengan sebaran kesalahan ke kedua arah (*Good* dan *Poor*).

> **Kesimpulan bisnis:** Random Forest sangat aman digunakan dalam manajemen risiko keuangan karena jarang sekali "tertukar" antara dua ujung ekstrem (Good ↔ Poor). Ini mengurangi risiko ganda: penolakan nasabah baik (kehilangan revenue) dan penerimaan nasabah berisiko tinggi (potensi gagal bayar).

### Fitur Paling Berpengaruh (Feature Importance)

![Feature Importance](FI.png)

5 fitur teratas yang paling memengaruhi prediksi skor kredit:

1. **Outstanding_Debt** — total utang nasabah yang belum dibayar
2. **Credit_Mix** — variasi jenis kredit yang dimiliki nasabah
3. **Interest_Rate** — suku bunga pinjaman yang dikenakan
4. **Credit_History_Age** — lama riwayat kredit (dalam bulan)
5. **Changed_Credit_Limit** — perubahan limit kredit

Insight ini dapat digunakan tim risiko untuk memprioritaskan variabel mana yang perlu diverifikasi lebih ketat saat proses underwriting manual pada kasus borderline.

### Dampak Bisnis (Simulasi)
Dengan akurasi ~81% pada Random Forest, sistem ini dapat:
- **Mengotomatisasi pra-skrining** mayoritas pengajuan, sehingga tim analis hanya perlu fokus pada ~20% kasus yang diprediksi berada di area abu-abu (borderline antara Standard–Poor atau Standard–Good).
- **Mempercepat waktu keputusan kredit** dari rata-rata beberapa hari menjadi hitungan menit untuk kasus-kasus yang jelas.
- **Mengurangi risiko bias subjektif** antar analis karena keputusan awal didasarkan pada model yang konsisten dan dapat diaudit.

---

## 🛠️ Tech Stack
- **Python**: pandas, numpy, re
- **Preprocessing**: scikit-learn (`KNNImputer`, `MinMaxScaler`, `LabelEncoder`)
- **Modeling**: scikit-learn (`RandomForestClassifier`, `GradientBoostingClassifier`, `LogisticRegression`)
- **Visualisasi**: matplotlib, seaborn

---

## 📂 Struktur Proyek
```
.
├── creditpred_cleaned.ipynb   # Notebook utama: cleaning, imputation, modeling, evaluasi
├── CM.png                      # Confusion matrix tiap model
├── FI.png                       # Feature importance (Random Forest)
└── README.md                    # Dokumentasi proyek (file ini)
```

---

## 🚀 Potensi Pengembangan Lanjutan
- Hyperparameter tuning (GridSearchCV / Optuna) untuk meningkatkan akurasi Random Forest dan Gradient Boosting.
- Menangani **class imbalance** antara kelas Good, Standard, dan Poor menggunakan teknik seperti SMOTE.
- Eksplorasi model boosting lain (XGBoost, LightGBM, CatBoost) untuk perbandingan performa.
- Membangun pipeline deployment (API) agar model dapat diintegrasikan langsung ke sistem pengajuan pinjaman.

---

*Catatan: Business case pada README ini disusun sebagai narasi ilustratif untuk konteks portofolio, berdasarkan dataset publik credit score classification.*
