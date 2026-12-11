# ⚖️ Legal Case-Based Reasoning (CBR) for Traffic Accident Sentencing Analysis

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-TF--IDF-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-IndoBERT-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/indobenchmark/indobert-base-p1)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Sistem **Case-Based Reasoning (CBR)** *end-to-end* untuk penelusuran preseden dan estimasi tingkat hukuman pidana perkara kecelakaan lalu lintas (**Pasal 310 UU No. 22/2009 tentang LLAJ**) menggunakan korpus putusan **PN Kepanjen, PN Malang, dan PN Surabaya** dari Direktori Putusan Mahkamah Agung RI.

> **Live Demo:** `[Tambahkan URL Streamlit Cloud setelah deploy]`  
> **Artikel Ilmiah (IEEE):** [`docs/paper_ieee.pdf`](docs/paper_ieee.pdf)

---

## Daftar Isi

1. [Latar Belakang & Masalah](#1-latar-belakang--masalah)
2. [Fitur Utama](#2-fitur-utama)
3. [Arsitektur Pipeline](#3-arsitektur-pipeline)
4. [Data Auditing & Evolusi Proyek (v1 → v2)](#4-data-auditing--evolusi-proyek-v1--v2)
5. [Hasil Benchmark LOOCV & Analisis Kegagalan](#5-hasil-benchmark-loocv--analisis-kegagalan)
6. [Struktur Repositori](#6-struktur-repositori)
7. [Cara Menjalankan Secara Lokal](#7-cara-menjalankan-secara-lokal)


---

## 1. Latar Belakang & Masalah

Penelusuran preseden putusan kecelakaan lalu lintas secara manual di Direktori Putusan Mahkamah Agung memakan waktu dan berisiko memunculkan **disparitas putusan** antar perkara dengan fakta serupa. Alih-alih membangun klasifikasi *black-box*, proyek ini menerapkan paradigma **Case-Based Reasoning (CBR)** agar setiap rekomendasi kategori hukuman dan estimasi durasi pidana dapat ditelusuri kembali secara transparan ke putusan sumbernya (*explainable legal decision support*).

---

## 2. Fitur Utama

* **Object-Level PDF Watermark Filtering:** Menyaring teks *watermark* vertikal/diagonal Mahkamah Agung RI langsung pada lapisan objek karakter `pdfplumber` sebelum ekstraksi teks.
* **Structured Legal Extraction & Domain Auditing:** Mengekstrak nomor perkara, tanggal putusan, pasal, kronologi kecelakaan, blok amar setelah `MENGADILI`, serta mengonversi durasi pidana terbilang (misal `1 (satu) tahun dan 6 (enam) bulan`) menjadi nilai numerik bulan sambil menyaring dokumen *out-of-domain*.
* **Dual Retrieval Engine:** Membandingkan pencarian preseden berbasis **TF-IDF Refined** (*Indonesian legal stopwords* + *bigram* + fitur pasal) dan **IndoBERT** (`indobenchmark/indobert-base-p1`) dengan *attention-masked mean pooling* dan normalisasi L2.
* **Hybrid Case Reuse:** Menghasilkan prediksi **Sentencing Severity Tier** (*Ringan / Sedang / Berat*) melalui *weighted similarity voting* sekaligus **estimasi durasi penjara (bulan)** berbasis rata-rata tertimbang.
* **Interactive Streamlit App:** Antarmuka demo siap pakai dengan skenario uji cepat, pemilih *engine* & nilai `Top-K`, visualisasi skor kemiripan, serta tab eksplorasi basis kasus dan hasil *benchmark*.

---

## 3. Arsitektur Pipeline

```text
PDF Putusan MA (36 Dokumen Mentah)
   │
   ▼  [1. Case Base Construction]  src/preprocessing.py
      pdfplumber char-level watermark filter + regex noise cleaning
Teks Bersih (.txt)
   │
   ▼  [2. Case Representation]     src/extractor.py
      Ekstraksi pasal, fakta LLAJ, amar, durasi bulan, & filter domain
Korpus Valid (34 Putusan LLAJ — Ringan: 13 | Sedang: 10 | Berat: 11)
   │
   ▼  [3. Case Retrieval & Reuse]  src/retriever.py
      TF-IDF (ID Legal Stopwords + Pasal) vs Frozen IndoBERT
Top-K Preseden + Prediksi Tier Hukuman & Estimasi Durasi (Bulan)
   │
   ▼  [4. Evaluation & Deployment] src/benchmark.py (LOOCV) & app/streamlit_app.py
```

---

## 4. Data Auditing & Evolusi Proyek (v1 → v2)

Salah satu fokus utama proyek ini adalah audit kualitas data dan diagnosis *failure mode* secara sistematis dari prototipe awal (**v1**) ke arsitektur modular (**v2**):

| Aspek | Baseline Akademik (v1) | Refined Pipeline (v2) |
| :--- | :--- | :--- |
| **Ekstraksi PDF** | `page.extract_text()` mentah; karakter *watermark* MA memecah kata (misal `pidana pen g jara`), sehingga seluruh putusan penjara gagal terdeteksi (22 Bebas, 8 Denda, 6 Lainnya, 0 Penjara). | Filter objek karakter `pdfplumber` (`upright`, ukuran font $\le 22$, warna teks gelap) memulihkan **35/35 putusan penjara** beserta durasi eksaknya (3–51 bulan). |
| **Hygiene Korpus** | 36 dokumen diproses tanpa verifikasi domain. | Filter otomatis menandai 2 dokumen *out-of-domain* (1 Praperadilan `pid.pra` & 1 pencurian dengan kekerasan), menyisakan **34 putusan LLAJ valid** (`cases_audit.csv` tetap disimpan untuk transparansi). |
| **Formulasi Target** | Klasifikasi jenis vonis (`Penjara/Bebas/Denda/Lainnya`) yang menjadi tidak informatif setelah 100% putusan LLAJ valid terbukti berujung penjara. | **3 Tingkat Berat Hukuman** yang seimbang: **Ringan ($\le 6$ bln: 13)**, **Sedang (7–18 bln: 10)**, **Berat ($> 18$ bln: 11)** + regresi durasi (**MAE dalam bulan**). |
| **Preprocessing & Fitur** | `stop_words='english'` pada korpus Bahasa Indonesia; potongan 1.000 karakter pertama setelah kata `"menimbang"`. | *Indonesian legal stopwords*, *unigram+bigram*, seleksi kalimat berbasis kepadatan kata kunci kecelakaan, serta penggabungan fitur **Pasal**. |
| **Evaluasi** | Split tunggal 80:20 (8 sampel uji) dengan *oversampling* duplikasi yang mendominasi slot *top-k*. | **Leave-One-Out Cross-Validation (LOOCV)** penuh pada 34 kasus tanpa duplikasi dokumen (*zero data leakage*). |

---

## 5. Hasil Benchmark LOOCV & Analisis Kegagalan

![Perbandingan Benchmark LOOCV](docs/benchmark_comparison.png)

### Tabel Komparasi Model (LOOCV, N = 34)

| Model | K | Accuracy (%) | Precision W (%) | Recall W (%) | F1 Weighted (%) | F1 Macro (%) | MAE (Bulan) | Avg Top-K Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF Baseline (EN Stopwords) | 3 | 23.53 | 26.62 | 23.53 | 20.44 | 21.25 | 12.12 | 0.4339 |
| **TF-IDF Refined (ID Legal Stopwords + Pasal)** | **3** | **23.53** | **25.95** | **23.53** | **24.30** | **24.46** | **11.21** | **0.2445** |
| IndoBERT (`indobert-base-p1`) | 3 | 14.71 | 11.25 | 14.71 | 11.99 | 11.78 | 14.11 | 0.8997 |
| TF-IDF Baseline (EN Stopwords) | 5 | 14.71 | 11.49 | 14.71 | 11.15 | 11.59 | 12.16 | 0.4145 |
| TF-IDF Refined (ID Legal Stopwords + Pasal) | 5 | 20.59 | 19.77 | 20.59 | 19.80 | 20.32 | 12.00 | 0.2225 |
| IndoBERT (`indobert-base-p1`) | 5 | 20.59 | 15.35 | 20.59 | 16.76 | 16.21 | 12.79 | 0.8930 |

*Referensi Naive Baseline (N = 34, mean = 15.91 bulan, median = 10.00 bulan): Majority-class accuracy = **38.24%** (`Ringan`); Naive median predictor MAE = **10.09 bulan**; Naive mean predictor MAE = **11.18 bulan**.*

### Temuan Kunci (*Key Learnings*)

1. **Perbaikan Leksikal Memberi Peningkatan Konsisten:** Menyaring *Indonesian legal stopwords* dan menambahkan fitur pasal mendongkrak **F1-Macro sebesar +3.21 pp ($K=3$)** dan **+8.73 pp ($K=5$)**, menekan MAE menjadi **11.21 bulan**, serta menghasilkan performa terbaik pada kelas **Berat (> 18 bln)** dengan **F1 = 0.40** (*precision* 0.44, *recall* 0.36).
2. **Spurious Similarity pada Baseline:** Rata-rata *cosine similarity* model *Refined* (`0.2445`) lebih rendah daripada *Baseline* (`0.4339`), namun kualitas klasifikasinya lebih tinggi. Kata fungsi dan kosakata prosedural pengadilan (*"bahwa"*, *"terdakwa"*, *"menimbang"*) sebelumnya menciptakan kemiripan semu antar dokumen.
3. **Anisotropy pada Frozen IndoBERT:** Meski mencatat skor *cosine similarity* tertinggi (`0.8930–0.8997`), *frozen* `indobert-base-p1` mengalami *representation collapse* (kelas `Sedang` mencatat **F1 = 0.00** pada $K=3$ dan $K=5$). Tanpa *contrastive fine-tuning* (Sentence-BERT/SimCSE), *embedding* Transformer mentah tidak otomatis mengungguli TF-IDF pada korpus hukum berukuran kecil.
4. **Batas Informasi Teks Kronologi:** Performa seluruh model yang masih berada di bawah *naive baseline* mencerminkan realita hukum pidana lalu lintas: lama hukuman penjara tidak semata ditentukan oleh kronologi tabrakan, melainkan sangat dipengaruhi oleh bagian **"Hal-Hal yang Meringankan & Memberatkan"**—khususnya adanya **perdamaian dan santunan dengan keluarga korban**, status terdakwa anak, atau sikap kooperatif di persidangan.

---

## 6. Struktur Repositori

```text
Legal CBR Traffic Verdict/
├── app/
│   └── streamlit_app.py            # Aplikasi demo interaktif Streamlit
├── data/
│   ├── raw/                        # Dokumen PDF mentah putusan MA (diabaikan di Git)
│   ├── processed/
│   │   ├── cases_v2.csv            # Dataset terstruktur 34 putusan LLAJ valid
│   │   ├── cases_v2.json           # Versi JSON dari cases_v2
│   │   └── cases_audit.csv         # Log audit seluruh 36 dokumen beserta status filter
│   └── eval/
│       ├── benchmark_results.csv   # Ringkasan metrik LOOCV TF-IDF vs IndoBERT
│       └── classification_reports.txt
├── docs/
│   ├── benchmark_comparison.png    # Visualisasi hasil benchmark LOOCV
│   └── paper_ieee.pdf              # Artikel ilmiah versi akademik
├── models/
│   ├── tfidf_vectorizer.joblib     # Cache vectorizer TF-IDF
│   └── indobert_embeddings.npy     # Cache embedding IndoBERT (34 x 768)
├── notebooks/                      # Notebook eksplorasi awal (v1)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Ekstraksi PDF anti-watermark & Indonesian legal stopwords
│   ├── extractor.py                # Ekstraksi metadata, durasi bulan, & domain hygiene filter
│   ├── retriever.py                # Class CaseRetriever (TF-IDF & IndoBERT)
│   └── benchmark.py                # Evaluasi LOOCV komparatif
├── run_pipeline.py                 # Entry point eksekusi end-to-end
├── requirements.txt
└── README.md
```

---

## 7. Cara Menjalankan Secara Lokal

### Prasyarat
* Python 3.10+ (diuji pada Python 3.11)
* Koneksi internet saat eksekusi pertama `IndoBERT` untuk mengunduh bobot `indobenchmark/indobert-base-p1` dari Hugging Face (opsional jika menggunakan cache `models/indobert_embeddings.npy`)

### Instalasi & Eksekusi

```powershell
# 1. Clone repositori
git clone [https://github.com/3cdiqolbu/legal-cbr-traffic-verdict.git](https://github.com/3cdiqolbu/legal-cbr-traffic-verdict.git)
cd legal-cbr-traffic-verdict

# 2. Buat dan aktifkan virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Instal dependensi
pip install -r requirements.txt
```

#### Menjalankan Pipeline Penuh (dari PDF Mentah di `data/raw/`)
```powershell
# Jalankan seluruh tahap: ekstraksi PDF -> cleaning -> dataset v2 -> benchmark TF-IDF & IndoBERT
python run_pipeline.py

# Atau uji cepat menggunakan TF-IDF saja (lewati unduhan model IndoBERT)
python run_pipeline.py --skip-indobert
```

#### Menjalankan Modul Evaluasi & Demo Streamlit (Menggunakan `cases_v2.csv`)
```powershell
# Jalankan ulang benchmark LOOCV
python -m src.benchmark

# Luncurkan antarmuka web interaktif
python -m streamlit run app/streamlit_app.py
```

### Cuplikan Aplikasi
> *Tambahkan screenshot halaman **Analisis Kasus Baru** dan **Basis Kasus & Benchmark** di folder `docs/` lalu tautkan di sini:*
>
> `![Demo Streamlit](docs/streamlit_demo.png)`

---