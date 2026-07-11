"""
Aplikasi Image Detection — Deteksi Penyakit Daun Tanaman
=========================================================
Cara menjalankan (di terminal lokal, BUKAN di Colab):
    pip install -r requirements.txt
    streamlit run app.py

Pastikan file berikut ada di folder yang sama dengan app.py ini:
    - model_weights.weights.h5   (hasil model.save_weights(...) dari notebook)
    - class_names.json           (daftar nama kelas, hasil json.dump(...) dari notebook)

CATATAN: app.py ini memuat HANYA bobot model (bukan file model penuh), karena
versi Keras di Colab vs lokal tidak selalu bisa disamakan. Arsitektur model
dibangun ulang persis seperti di notebook, lalu bobotnya dimuat ke situ.
"""

import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

# ------------------------------------------------------------------
# Konfigurasi halaman
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Deteksi Penyakit Daun Tanaman",
    page_icon="🌿",
    layout="wide",
)

IMG_SIZE = (224, 224)
WEIGHTS_PATH = "model_weights.weights.h5"
CLASS_NAMES_PATH = "class_names.json"


# ------------------------------------------------------------------
# Basis pengetahuan penyakit tanaman
# Key dicocokkan dengan potongan nama kelas dataset (format umum:
# "NamaTanaman___NamaPenyakit", contoh: "Tomato___Early_blight")
# Bisa ditambah/disesuaikan sesuai kelas yang benar-benar ada di class_names.json Anda.
# ------------------------------------------------------------------
DISEASE_INFO = {
    "healthy": {
        "nama": "Sehat",
        "deskripsi": "Daun tidak menunjukkan gejala penyakit. Warna hijau merata, tidak ada bercak, layu, atau perubahan tekstur.",
        "gejala": ["Warna daun hijau segar dan merata", "Tidak ada bercak atau lubang", "Tidak ada layu atau perubahan bentuk daun"],
        "penanganan": ["Lanjutkan perawatan rutin (penyiraman, pemupukan)", "Tetap pantau berkala untuk deteksi dini jika ada perubahan"],
    },
    "early_blight": {
        "nama": "Early Blight (Bercak Daun Awal)",
        "deskripsi": "Penyakit jamur yang disebabkan oleh Alternaria, umum menyerang tomat dan kentang. Muncul sebagai bercak cokelat konsentris menyerupai cincin target.",
        "gejala": ["Bercak cokelat berbentuk cincin konsentris", "Biasanya muncul dulu di daun bagian bawah/tua", "Daun menguning di sekitar bercak lalu rontok"],
        "penanganan": ["Buang dan musnahkan daun yang terinfeksi", "Rotasi tanaman, hindari menanam famili yang sama berturut-turut", "Gunakan fungisida berbahan aktif klorotalonil/mankozeb sesuai dosis anjuran", "Jaga jarak tanam agar sirkulasi udara baik"],
    },
    "late_blight": {
        "nama": "Late Blight (Busuk Daun)",
        "deskripsi": "Disebabkan oleh Phytophthora infestans, penyakit ini menyebar sangat cepat terutama di cuaca lembap dan bisa menghancurkan tanaman dalam hitungan hari.",
        "gejala": ["Bercak hijau gelap kebasahan yang cepat meluas", "Muncul lapisan putih seperti kapas di bawah daun saat lembap", "Daun dan batang membusuk dengan cepat"],
        "penanganan": ["Segera cabut & musnahkan tanaman yang terinfeksi parah", "Semprot fungisida sistemik sesegera mungkin", "Hindari penyiraman dari atas (overhead) yang membasahi daun", "Tingkatkan sirkulasi udara di sekitar tanaman"],
    },
    "bacterial_spot": {
        "nama": "Bacterial Spot (Bercak Bakteri)",
        "deskripsi": "Infeksi bakteri (Xanthomonas) yang menyebabkan bercak kecil kehitaman pada daun dan buah.",
        "gejala": ["Bercak kecil berair, lama-lama menghitam", "Bagian tengah bercak bisa berlubang", "Daun menguning di sekitar bercak"],
        "penanganan": ["Gunakan bibit/benih bersertifikat bebas penyakit", "Semprot bakterisida berbasis tembaga", "Hindari bekerja di kebun saat daun basah (menyebarkan bakteri)", "Rotasi tanaman minimal 2 tahun"],
    },
    "leaf_mold": {
        "nama": "Leaf Mold (Kapang Daun)",
        "deskripsi": "Penyakit jamur yang umum di rumah kaca/lingkungan lembap, disebabkan oleh Passalora fulva.",
        "gejala": ["Bercak kuning pucat di permukaan atas daun", "Lapisan seperti beludru hijau-zaitun di bawah daun", "Daun menggulung dan mengering"],
        "penanganan": ["Kurangi kelembapan, perbaiki ventilasi", "Hindari penyiraman yang membasahi daun", "Aplikasikan fungisida jika sudah parah"],
    },
    "septoria_leaf_spot": {
        "nama": "Septoria Leaf Spot",
        "deskripsi": "Penyakit jamur yang menyebabkan bercak kecil bulat dengan pusat abu-abu pada daun, umum pada tomat.",
        "gejala": ["Bercak kecil bulat dengan tepi gelap, pusat abu-abu", "Menyebar dari daun bawah ke atas", "Daun menguning lalu gugur"],
        "penanganan": ["Buang daun terinfeksi di awal gejala", "Mulsa untuk mencegah percikan tanah ke daun", "Fungisida berbasis tembaga atau klorotalonil"],
    },
    "spider_mites": {
        "nama": "Spider Mites (Tungau Laba-laba)",
        "deskripsi": "Hama kecil yang menghisap cairan daun, sering muncul di kondisi panas dan kering.",
        "gejala": ["Bintik-bintik kuning/perunggu pada daun", "Jaring halus di bawah daun pada infestasi berat", "Daun kering dan rontok"],
        "penanganan": ["Semprot air bertekanan untuk merontokkan tungau", "Gunakan akarisida/miticide jika infestasi parah", "Jaga kelembapan udara, tungau menyukai kondisi kering"],
    },
    "target_spot": {
        "nama": "Target Spot",
        "deskripsi": "Penyakit jamur (Corynespora cassiicola) dengan bercak menyerupai target/sasaran pada daun.",
        "gejala": ["Bercak cokelat dengan lingkaran konsentris", "Bisa menyebar ke batang dan buah", "Daun menguning dan gugur pada infeksi berat"],
        "penanganan": ["Rotasi tanaman", "Buang sisa tanaman terinfeksi setelah panen", "Fungisida sesuai anjuran jika diperlukan"],
    },
    "mosaic_virus": {
        "nama": "Mosaic Virus (Virus Mosaik)",
        "deskripsi": "Infeksi virus yang menyebabkan pola belang hijau-kuning pada daun, biasanya ditularkan lewat serangga vektor (kutu daun) atau alat yang terkontaminasi.",
        "gejala": ["Pola belang/mosaik hijau muda dan gelap", "Daun mengeriput dan tumbuh tidak normal", "Pertumbuhan tanaman terhambat"],
        "penanganan": ["Belum ada obat langsung — cabut & musnahkan tanaman terinfeksi", "Kendalikan serangga vektor (kutu daun)", "Sterilkan alat kebun sebelum berpindah tanaman", "Gunakan varietas tahan virus"],
    },
    "yellow_leaf_curl_virus": {
        "nama": "Yellow Leaf Curl Virus (Virus Keriting Daun Kuning)",
        "deskripsi": "Virus yang ditularkan oleh kutu kebul (whitefly), umum menyerang tomat, menyebabkan daun menguning dan menggulung.",
        "gejala": ["Daun menggulung ke atas", "Daun menguning terutama di tepi", "Tanaman kerdil, buah sedikit"],
        "penanganan": ["Kendalikan populasi kutu kebul dengan insektisida/perangkap kuning", "Gunakan mulsa reflektif untuk mengusir vektor", "Cabut tanaman yang terinfeksi berat", "Tanam varietas tahan virus jika tersedia"],
    },
    "rust": {
        "nama": "Rust (Karat Daun)",
        "deskripsi": "Penyakit jamur yang menghasilkan bintik-bintik oranye/cokelat kemerahan menyerupai karat pada permukaan daun.",
        "gejala": ["Bintik oranye/cokelat kemerahan menonjol", "Sering muncul di bagian bawah daun", "Daun menguning dan gugur dini"],
        "penanganan": ["Buang daun terinfeksi", "Perbaiki sirkulasi udara antar tanaman", "Fungisida berbahan aktif triazol/tembaga bila perlu"],
    },
    "scab": {
        "nama": "Scab (Kudis)",
        "deskripsi": "Penyakit jamur umum pada apel dan tanaman buah lain, menyebabkan lesi gelap bertekstur kasar.",
        "gejala": ["Lesi cokelat-hijau zaitun, permukaan kasar", "Daun berkerut dan gugur dini", "Buah juga bisa terinfeksi dengan bercak serupa"],
        "penanganan": ["Bersihkan daun gugur di sekitar tanaman (sumber infeksi musim depan)", "Fungisida preventif saat musim semi/awal pertumbuhan", "Pilih varietas tahan scab bila menanam ulang"],
    },
    "powdery_mildew": {
        "nama": "Powdery Mildew (Embun Tepung)",
        "deskripsi": "Penyakit jamur yang menghasilkan lapisan putih seperti tepung di permukaan daun.",
        "gejala": ["Lapisan putih seperti tepung di permukaan daun", "Daun menguning dan mengerut", "Pertumbuhan tanaman terhambat"],
        "penanganan": ["Semprot larutan baking soda ringan atau fungisida sulfur", "Perbaiki sirkulasi udara, kurangi kepadatan tanam", "Hindari pemupukan nitrogen berlebih"],
    },
    "common_rust": {
        "nama": "Common Rust (Karat Umum Jagung)",
        "deskripsi": "Penyakit jamur pada jagung yang menghasilkan pustula cokelat kemerahan di kedua sisi daun.",
        "gejala": ["Pustula kecil cokelat kemerahan tersebar", "Muncul di kedua permukaan daun", "Daun mengering pada infeksi berat"],
        "penanganan": ["Tanam varietas tahan karat", "Fungisida jika terdeteksi dini dan infeksi meluas cepat", "Rotasi tanaman"],
    },
    "gray_leaf_spot": {
        "nama": "Gray Leaf Spot (Bercak Daun Abu-abu)",
        "deskripsi": "Penyakit jamur pada jagung dengan bercak persegi panjang keabu-abuan sejajar tulang daun.",
        "gejala": ["Bercak memanjang keabu-abuan/cokelat", "Sejajar dengan tulang daun", "Daun mengering dari ujung"],
        "penanganan": ["Rotasi tanaman dengan non-inang", "Olah sisa tanaman untuk kurangi sumber infeksi", "Fungisida bila infeksi berat dan cuaca mendukung penyebaran"],
    },
    "black_rot": {
        "nama": "Black Rot (Busuk Hitam)",
        "deskripsi": "Penyakit jamur yang umum pada anggur dan kubis-kubisan, menyebabkan bercak cokelat-hitam dan pembusukan.",
        "gejala": ["Bercak cokelat kehitaman dengan tepi kuning", "Jaringan daun mengering dan rapuh", "Bisa menyebar ke buah/batang"],
        "penanganan": ["Pangkas dan musnahkan bagian terinfeksi", "Fungisida preventif di awal musim tanam", "Jaga sanitasi kebun, buang sisa tanaman sakit"],
    },
    "leaf_scorch": {
        "nama": "Leaf Scorch (Daun Terbakar)",
        "deskripsi": "Kondisi daun yang tepinya mengering/menghitam seperti terbakar, bisa karena jamur atau stres lingkungan (kekurangan air, kelebihan pupuk).",
        "gejala": ["Tepi daun mengering dan menghitam/cokelat", "Bagian tengah daun kadang masih hijau", "Daun rapuh dan mudah patah"],
        "penanganan": ["Cek kecukupan air, siram teratur terutama saat kemarau", "Kurangi dosis pupuk jika berlebihan", "Jika penyebabnya jamur, gunakan fungisida sesuai anjuran"],
    },
    "haunglongbing": {
        "nama": "Huanglongbing / Citrus Greening",
        "deskripsi": "Penyakit bakteri serius pada jeruk, ditularkan oleh kutu psyllid, dapat mematikan pohon dalam beberapa tahun.",
        "gejala": ["Daun belang kuning tidak simetris (beda dari kekurangan nutrisi biasa)", "Buah kecil, asimetris, rasa pahit", "Pohon merana, daun rontok dari satu sisi"],
        "penanganan": ["Belum ada obat — kendalikan vektor psyllid secara ketat", "Cabut & musnahkan pohon yang terinfeksi parah agar tidak jadi sumber penular", "Gunakan bibit bersertifikat bebas penyakit"],
    },
}


def get_disease_info(class_name: str):
    """Cocokkan nama kelas dataset dengan basis pengetahuan di atas (best-effort matching)."""
    key = class_name.lower().replace(" ", "_")
    for k, v in DISEASE_INFO.items():
        if k in key:
            return v
    return {
        "nama": class_name.replace("_", " ").replace("___", " — "),
        "deskripsi": "Informasi detail untuk kelas ini belum tersedia di basis data aplikasi. Disarankan konsultasi dengan ahli agronomi/penyuluh pertanian setempat untuk penanganan yang tepat.",
        "gejala": ["Lihat karakteristik visual pada gambar yang diupload."],
        "penanganan": ["Konsultasikan dengan penyuluh pertanian atau ahli tanaman terdekat."],
    }


# ------------------------------------------------------------------
# Bangun ulang arsitektur model — HARUS PERSIS SAMA seperti di notebook
# ------------------------------------------------------------------
def build_model(num_classes):
    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


@st.cache_resource
def load_model_and_classes():
    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)
    model = build_model(num_classes=len(class_names))
    model.load_weights(WEIGHTS_PATH)
    return model, class_names


def predict(image: Image.Image, model, class_names):
    image = image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    top_label = class_names[top_idx]
    top_conf = float(preds[top_idx])

    top3_idx = preds.argsort()[-3:][::-1]
    top3 = [(class_names[i], float(preds[i])) for i in top3_idx]

    return top_label, top_conf, top3


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.header("🌿 Tentang Aplikasi")
    st.write(
        "Aplikasi ini menggunakan model **MobileNetV2** (transfer learning) "
        "untuk mendeteksi penyakit pada daun tanaman dari citra yang diupload."
    )
    st.divider()
    st.subheader("💡 Tips Foto yang Baik")
    st.markdown(
        "- Ambil foto **1 daun** dengan latar polos\n"
        "- Pastikan pencahayaan cukup, hindari bayangan\n"
        "- Fokuskan kamera pada bagian yang bergejala\n"
        "- Hindari foto blur atau terlalu jauh"
    )
    st.divider()
    st.subheader("🌱 Tips Perawatan Umum")
    st.markdown(
        "- Siram secukupnya, hindari daun basah berlama-lama\n"
        "- Jaga jarak tanam untuk sirkulasi udara\n"
        "- Rotasi tanaman tiap musim tanam\n"
        "- Buang & musnahkan bagian tanaman yang sakit\n"
        "- Lakukan pemupukan berimbang, hindari nitrogen berlebih"
    )

# ------------------------------------------------------------------
# Header utama
# ------------------------------------------------------------------
st.title("🌿 Deteksi Penyakit Daun Tanaman")
st.write(
    "Upload gambar daun tanaman, model akan memprediksi jenis penyakit "
    "(atau status sehat) berdasarkan citra daun, lengkap dengan penjelasan dan saran penanganan."
)

try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error(
        f"Gagal memuat model/class_names. Pastikan file '{WEIGHTS_PATH}' dan "
        f"'{CLASS_NAMES_PATH}' ada di folder yang sama dengan app.py.\n\nDetail error: {e}"
    )
    st.stop()

st.caption(f"Model dimuat — total {len(class_names)} kelas dikenali.")

# ------------------------------------------------------------------
# Histori deteksi (disimpan selama sesi aplikasi berjalan)
# Ini basis sederhana untuk dashboard "Enterprise Visual Intelligence":
# setiap prediksi dicatat, lalu dirangkum jadi statistik & alert.
# CATATAN: data ini bersifat sementara (hilang saat aplikasi direstart),
# bukan database persisten seperti sistem enterprise sungguhan.
# ------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------------------------------------------------------
# Tab navigasi
# ------------------------------------------------------------------
tab_deteksi, tab_dashboard, tab_ensiklopedia, tab_daftar_kelas = st.tabs(
    ["🔍 Deteksi Gambar", "📊 Dashboard", "📖 Ensiklopedia Penyakit", "📋 Daftar Kelas Model"]
)

# ---------------- TAB 1: Deteksi ----------------
with tab_deteksi:
    col_upload, col_hasil = st.columns([1, 1])
    uploaded_file = None
    info = None

    with col_upload:
        uploaded_file = st.file_uploader(
            "Pilih gambar daun (.jpg / .png)", type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Gambar yang diupload", use_container_width=True)

    with col_hasil:
        if uploaded_file is not None:
            with st.spinner("Memproses prediksi..."):
                label, confidence, top3 = predict(image, model, class_names)

            info = get_disease_info(label)

            # Catat ke histori untuk Dashboard
            import datetime
            st.session_state.history.append({
                "waktu": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "kelas": info["nama"],
                "kelas_mentah": label,
                "keyakinan": confidence,
                "status": "Sehat" if "healthy" in label.lower() else "Sakit",
            })

            st.subheader("Hasil Prediksi")
            if "healthy" in label.lower():
                st.success(f"**{info['nama']}** — Keyakinan {confidence * 100:.2f}%")
            else:
                st.warning(f"**{info['nama']}** — Keyakinan {confidence * 100:.2f}%")

            st.progress(min(confidence, 1.0))

            with st.expander("Lihat Top-3 kemungkinan"):
                for i, (cls, conf) in enumerate(top3, start=1):
                    st.write(f"{i}. {get_disease_info(cls)['nama']} — {conf * 100:.2f}%")
        else:
            st.info("Silakan upload gambar daun tanaman di sisi kiri untuk memulai deteksi.")

    # -------- Penjelasan detail penyakit hasil deteksi (di bawah upload) --------
    if uploaded_file is not None and info is not None:
        st.divider()
        st.subheader(f"📖 Tentang: {info['nama']}")

        colA, colB = st.columns(2)
        with colA:
            st.markdown("**Deskripsi**")
            st.write(info["deskripsi"])
            st.markdown("**Gejala Umum**")
            for g in info["gejala"]:
                st.markdown(f"- {g}")
        with colB:
            st.markdown("**Saran Penanganan**")
            for p in info["penanganan"]:
                st.markdown(f"- {p}")

        st.caption(
            "⚠️ Hasil deteksi bersifat prediksi otomatis berbasis citra, bukan diagnosis pasti. "
            "Untuk penanganan skala besar/komersial, konsultasikan dengan penyuluh pertanian atau ahli terkait."
        )

# ---------------- TAB: Dashboard ----------------
with tab_dashboard:
    st.subheader("📊 Dashboard — Enterprise Visual Intelligence")
    st.caption(
        "Ringkasan statistik & monitoring hasil deteksi selama aplikasi ini berjalan. "
        "(Data bersifat sementara per-sesi, akan direset saat aplikasi di-restart.)"
    )

    history = st.session_state.history

    if not history:
        st.info("Belum ada data deteksi. Lakukan deteksi di tab '🔍 Deteksi Gambar' terlebih dahulu untuk melihat dashboard.")
    else:
        import pandas as pd

        df = pd.DataFrame(history)

        # ---- Ringkasan metrik utama ----
        col1, col2, col3, col4 = st.columns(4)
        total = len(df)
        total_sakit = int((df["status"] == "Sakit").sum())
        total_sehat = int((df["status"] == "Sehat").sum())
        rata_keyakinan = df["keyakinan"].mean() * 100

        col1.metric("Total Deteksi", total)
        col2.metric("Terdeteksi Sakit", total_sakit)
        col3.metric("Terdeteksi Sehat", total_sehat)
        col4.metric("Rata-rata Keyakinan", f"{rata_keyakinan:.1f}%")

        st.divider()

        # ---- Alert otomatis ----
        st.markdown("### 🔔 Alert & Notifikasi")
        low_conf = df[df["keyakinan"] < 0.6]
        if not low_conf.empty:
            st.warning(
                f"⚠️ Ada **{len(low_conf)}** hasil deteksi dengan tingkat keyakinan rendah (<60%). "
                f"Disarankan ambil ulang foto dengan pencahayaan lebih baik untuk hasil yang lebih akurat."
            )
        if total_sakit > 0:
            penyakit_terbanyak = (
                df[df["status"] == "Sakit"]["kelas"].value_counts().idxmax()
            )
            jumlah_terbanyak = df[df["status"] == "Sakit"]["kelas"].value_counts().max()
            st.error(
                f"🚨 Penyakit paling sering terdeteksi: **{penyakit_terbanyak}** "
                f"({jumlah_terbanyak}x). Pertimbangkan tindakan penanganan segera "
                f"(lihat tab Ensiklopedia Penyakit)."
            )
        if low_conf.empty and total_sakit == 0:
            st.success("✅ Tidak ada alert. Semua deteksi menunjukkan status sehat dengan keyakinan baik.")

        st.divider()

        # ---- Grafik distribusi kelas terdeteksi ----
        st.markdown("### 📈 Distribusi Hasil Deteksi")
        colG1, colG2 = st.columns(2)
        with colG1:
            st.write("**Jumlah deteksi per kelas**")
            st.bar_chart(df["kelas"].value_counts())
        with colG2:
            st.write("**Proporsi Sehat vs Sakit**")
            st.bar_chart(df["status"].value_counts())

        st.write("**Tren tingkat keyakinan tiap deteksi**")
        st.line_chart(df["keyakinan"].reset_index(drop=True))

        st.divider()

        # ---- Tabel riwayat & laporan ----
        st.markdown("### 📋 Riwayat Deteksi (Log)")
        st.dataframe(
            df[["waktu", "kelas", "status", "keyakinan"]]
            .rename(columns={"waktu": "Waktu", "kelas": "Kelas Terdeteksi", "status": "Status", "keyakinan": "Keyakinan"})
            .assign(Keyakinan=lambda d: (d["Keyakinan"] * 100).round(2).astype(str) + "%")
            .iloc[::-1],  # terbaru di atas
            use_container_width=True,
        )

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Laporan (CSV)", data=csv, file_name="laporan_deteksi_penyakit_tanaman.csv", mime="text/csv"
        )

        if st.button("🗑️ Reset Histori"):
            st.session_state.history = []
            st.rerun()


with tab_ensiklopedia:
    st.subheader("📖 Ensiklopedia Penyakit Tanaman")
    st.write(
        "Kumpulan informasi penyakit yang dapat dikenali aplikasi ini, "
        "termasuk gejala dan cara penanganannya."
    )

    search = st.text_input("🔎 Cari penyakit (ketik nama penyakit)")

    for key, dinfo in DISEASE_INFO.items():
        if search and search.lower() not in dinfo["nama"].lower():
            continue
        with st.expander(dinfo["nama"]):
            st.markdown("**Deskripsi**")
            st.write(dinfo["deskripsi"])
            colA, colB = st.columns(2)
            with colA:
                st.markdown("**Gejala**")
                for g in dinfo["gejala"]:
                    st.markdown(f"- {g}")
            with colB:
                st.markdown("**Penanganan**")
                for p in dinfo["penanganan"]:
                    st.markdown(f"- {p}")

# ---------------- TAB 3: Daftar kelas model ----------------
with tab_daftar_kelas:
    st.subheader("📋 Daftar Kelas yang Dikenali Model")
    st.write(f"Model ini dilatih untuk mengenali **{len(class_names)} kelas** berikut:")
    cols = st.columns(3)
    for i, cname in enumerate(class_names):
        with cols[i % 3]:
            st.write(f"- {cname.replace('_', ' ').replace('___', ' — ')}")