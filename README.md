# 🌿 Deteksi Penyakit Daun Tanaman

Aplikasi web sederhana berbasis **Streamlit** untuk mendeteksi penyakit pada daun tanaman dari citra yang diupload, menggunakan model **MobileNetV2** (transfer learning) yang dilatih di Google Colab.

Fitur:
- Upload gambar daun → prediksi jenis penyakit / status sehat
- Top-3 kemungkinan hasil prediksi beserta tingkat keyakinan
- Ensiklopedia penyakit tanaman (gejala & cara penanganan)
- Daftar lengkap kelas yang dikenali model
- Tips foto & tips perawatan tanaman

---

## 📁 Struktur Folder

Sebelum mulai, pastikan folder project Anda berisi file-file berikut (semua harus berada di **satu folder yang sama**):

```
deteksi_penyakit_tanaman/
├── app.py
├── requirements.txt
├── model_weights.weights.h5   ← hasil model.save_weights() dari notebook
├── class_names.json           ← hasil json.dump(class_names) dari notebook
└── README.md
```

> `model_weights.weights.h5` dan `class_names.json` **tidak dibuat oleh README ini** — keduanya diambil dari notebook Colab setelah training selesai. Lihat bagian [Menyiapkan File Model](#-menyiapkan-file-model-dari-colab) di bawah.

---

## 🔧 Persiapan Awal (sekali saja)

### 1. Pastikan Python sudah terinstall
Cek versi Python di terminal:
```bash
python --version
```
Disarankan Python 3.10 atau 3.11. Kalau belum ada, download dari [python.org](https://www.python.org/downloads/).

### 2. Buat Virtual Environment (venv)
Virtual environment memisahkan package project ini dari instalasi Python global di komputer Anda — ini penting supaya versi TensorFlow/Keras tidak bentrok dengan project lain.

Buka terminal, arahkan (`cd`) ke folder project, lalu jalankan:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Windows (Command Prompt / CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

Setelah aktif, di depan baris terminal akan muncul tanda `(.venv)` — ini menandakan venv sudah aktif dan siap dipakai.

> ⚠️ **Penting:** setiap kali membuka terminal baru untuk mengerjakan project ini, jangan lupa aktifkan venv lagi dengan perintah `activate` di atas sebelum menjalankan `pip install` atau `streamlit run`.

### 3. Install semua dependency
Dengan venv sudah aktif, jalankan:
```bash
pip install --default-timeout=1000 -r requirements.txt
```

Catatan:
- `--default-timeout=1000` mencegah proses gagal di tengah jalan kalau koneksi internet lambat (TensorFlow ukurannya besar, ~300MB+).
- Proses ini bisa memakan waktu beberapa menit tergantung kecepatan internet.

### 4. Verifikasi instalasi
Pastikan TensorFlow & Streamlit berhasil terinstall:
```bash
pip show tensorflow
pip show streamlit
```
Keduanya harus menampilkan info versi (bukan "WARNING: Package(s) not found").

---

## 🧠 Menyiapkan File Model dari Colab

Aplikasi ini **tidak memuat file model penuh** (`.h5`/`.keras`), melainkan **hanya bobotnya (weights)**. Ini untuk menghindari error deserialisasi akibat perbedaan versi Keras antara Colab dan komputer lokal.

Di notebook Colab, setelah training selesai, jalankan cell berikut:

```python
# Simpan bobot model saja
model.save_weights("model_weights.weights.h5")

# Simpan daftar nama kelas
import json
with open("class_names.json", "w") as f:
    json.dump(class_names, f)
```

Lalu **download kedua file** tersebut dari panel File di Colab (klik kanan pada file → Download), dan taruh di folder project ini (sejajar dengan `app.py`).

---

## ▶️ Menjalankan Aplikasi

Pastikan:
1. Venv sudah aktif — terminal menampilkan `(.venv)`
2. `model_weights.weights.h5` dan `class_names.json` sudah ada di folder project

Lalu jalankan:
```bash
streamlit run app.py
```

Browser akan otomatis terbuka ke:
```
http://localhost:8501
```

Kalau tidak terbuka otomatis, salin URL tersebut ke browser secara manual.

Untuk menghentikan aplikasi, kembali ke terminal dan tekan `Ctrl + C`.

---

## 🛠️ Troubleshooting Umum

| Masalah | Kemungkinan Penyebab & Solusi |
|---|---|
| `pip install` gagal / timeout | Koneksi internet lambat. Gunakan `pip install --default-timeout=1000 -r requirements.txt`, atau install `tensorflow` secara terpisah dulu. |
| `pip show tensorflow` → "Not found" padahal sudah install | Venv belum aktif saat instalasi. Aktifkan venv dulu (`.venv\Scripts\activate`), lalu install ulang. |
| Error `quantization_config` / `could not be deserialized` saat load model | Versi Keras di Colab dan lokal berbeda. Aplikasi ini sudah didesain menghindari masalah ini dengan memuat **weights saja** (lihat bagian [Menyiapkan File Model](#-menyiapkan-file-model-dari-colab)) — pastikan Anda memakai `model_weights.weights.h5`, bukan file `.h5`/`.keras` hasil `model.save()` biasa. |
| `No model config found in the file` | File yang dipakai bukan hasil `model.save_weights()`, melainkan file model penuh yang namanya diubah. Download ulang file yang benar dari Colab. |
| Aplikasi tetap menampilkan error lama setelah file diganti | Streamlit meng-cache resource (`@st.cache_resource`). Hentikan proses dengan `Ctrl+C` di terminal, lalu jalankan ulang `streamlit run app.py` (refresh browser saja tidak cukup). |
| Error `ResourceExhaustedError` / OOM saat load model | RAM/VRAM tidak cukup. Tutup aplikasi lain yang berat, atau gunakan komputer dengan RAM lebih besar. |

---

## 📦 Isi `requirements.txt`

```
streamlit
tensorflow==2.20.0
pillow
numpy
```

> Jika versi TensorFlow perlu dikunci ke versi tertentu (misal untuk mencocokkan versi di Colab), ubah baris `tensorflow` menjadi `tensorflow==<versi>`, contoh: `tensorflow==2.20.0`.

---

## 📝 Catatan Tambahan

- Arsitektur model di `app.py` (fungsi `build_model()`) harus **selalu sinkron** dengan arsitektur model yang didefinisikan di notebook. Kalau notebook diubah (misalnya jumlah unit Dense, tambah layer, dll), `app.py` juga perlu disesuaikan, atau `load_weights()` akan gagal karena bentuk (shape) bobot tidak cocok.
- Basis pengetahuan penyakit di `app.py` (variabel `DISEASE_INFO`) dicocokkan otomatis berdasarkan nama kelas dari `class_names.json`. Jika ada kelas yang belum dikenali basis data ini, aplikasi tetap berjalan dan menampilkan pesan umum sebagai fallback.