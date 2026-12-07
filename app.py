import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Early Warning System — Risiko Dropout Mahasiswa",
    page_icon="🎓",
    layout="wide",
)

# Daftar 36 fitur standar dataset Predict Students' Dropout and Academic Success (Kaggle/UCI)
DEFAULT_36_FEATURES = [
    ("Marital status", 1, "Status Pernikahan (1=Single, 2=Married, 3=Widower, 4=Divorced, 5=Facto union, 6=Legally separated)", "int"),
    ("Application mode", 17, "Jalur Pendaftaran (kode numerik dataset, misal 1=1st phase, 17=2nd phase)", "int"),
    ("Application order", 1, "Urutan Pilihan Program Studi (0=pilihan pertama s.d. 9)", "int"),
    ("Course", 9238, "Kode Program Studi (misal 9238, 9147, 9500, 9773, dll.)", "int"),
    ("Daytime/evening attendance", 1, "Waktu Perkuliahan (1=Daytime / Reguler Pagi, 0=Evening / Malam)", "int"),
    ("Previous qualification", 1, "Pendidikan Sebelumnya (1=Secondary education, dll.)", "int"),
    ("Previous qualification (grade)", 122.0, "Nilai Kualifikasi Pendidikan Sebelumnya (0 - 200)", "float"),
    ("Nacionality", 1, "Kode Kewarganegaraan (1=Portuguese/Lokal)", "int"),
    ("Mother's qualification", 19, "Kode Pendidikan Terakhir Ibu", "int"),
    ("Father's qualification", 12, "Kode Pendidikan Terakhir Ayah", "int"),
    ("Mother's occupation", 5, "Kode Pekerjaan Ibu", "int"),
    ("Father's occupation", 9, "Kode Pekerjaan Ayah", "int"),
    ("Admission grade", 127.3, "Nilai Ujian Masuk Perguruan Tinggi (0 - 200)", "float"),
    ("Displaced", 1, "Mahasiswa Perantau / Luar Kota (1=Ya, 0=Tidak)", "int"),
    ("Educational special needs", 0, "Kebutuhan Khusus Pendidikan (1=Ya, 0=Tidak)", "int"),
    ("Debtor", 0, "Memiliki Tunggakan Biaya Kuliah (1=Ya, 0=Tidak)", "int"),
    ("Tuition fees up to date", 1, "Pembayaran SPP Tepat Waktu / Lunas (1=Ya, 0=Tidak)", "int"),
    ("Gender", 1, "Jenis Kelamin (1=Laki-laki, 0=Perempuan)", "int"),
    ("Scholarship holder", 0, "Penerima Beasiswa (1=Ya, 0=Tidak)", "int"),
    ("Age at enrollment", 20, "Usia Saat Mendaftar Kuliah (tahun)", "int"),
    ("International", 0, "Mahasiswa Internasional (1=Ya, 0=Tidak)", "int"),
    ("Curricular units 1st sem (credited)", 0, "Jumlah SKS/MK Diakui (Transfer) Semester 1", "int"),
    ("Curricular units 1st sem (enrolled)", 6, "Jumlah SKS/MK Diambil Semester 1", "int"),
    ("Curricular units 1st sem (evaluations)", 6, "Jumlah Evaluasi/Ujian Diikuti Semester 1", "int"),
    ("Curricular units 1st sem (approved)", 6, "Jumlah SKS/MK Lulus Semester 1", "int"),
    ("Curricular units 1st sem (grade)", 14.0, "Rata-rata Nilai Semester 1 (skala 0 - 20)", "float"),
    ("Curricular units 1st sem (without evaluations)", 0, "Jumlah MK Tanpa Evaluasi/Ujian Semester 1", "int"),
    ("Curricular units 2nd sem (credited)", 0, "Jumlah SKS/MK Diakui (Transfer) Semester 2", "int"),
    ("Curricular units 2nd sem (enrolled)", 6, "Jumlah SKS/MK Diambil Semester 2", "int"),
    ("Curricular units 2nd sem (evaluations)", 6, "Jumlah Evaluasi/Ujian Diikuti Semester 2", "int"),
    ("Curricular units 2nd sem (approved)", 6, "Jumlah SKS/MK Lulus Semester 2", "int"),
    ("Curricular units 2nd sem (grade)", 13.67, "Rata-rata Nilai Semester 2 (skala 0 - 20)", "float"),
    ("Curricular units 2nd sem (without evaluations)", 0, "Jumlah MK Tanpa Evaluasi/Ujian Semester 2", "int"),
    ("Unemployment rate", 10.8, "Tingkat Pengangguran Makroekonomi (%)", "float"),
    ("Inflation rate", 1.4, "Tingkat Inflasi (%)", "float"),
    ("GDP", 1.74, "Pertumbuhan GDP (%)", "float"),
]

FEATURE_GROUPS = {
    "1. Data Pendaftaran & Program Studi": [
        "Marital status", "Application mode", "Application order", "Course",
        "Daytime/evening attendance", "Previous qualification",
        "Previous qualification (grade)", "Admission grade"
    ],
    "2. Profil Demografi, Keluarga & Finansial": [
        "Nacionality", "Gender", "Age at enrollment", "Displaced", "International",
        "Educational special needs", "Debtor", "Tuition fees up to date",
        "Scholarship holder", "Mother's qualification", "Father's qualification",
        "Mother's occupation", "Father's occupation"
    ],
    "3. Performa Akademik Semester 1": [
        "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)"
    ],
    "4. Performa Akademik Semester 2": [
        "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)"
    ],
    "5. Indikator Makroekonomi": [
        "Unemployment rate", "Inflation rate", "GDP"
    ],
}


@st.cache_resource
def load_artifact(model_path: str = "dropout_rf_model.pkl"):
    return joblib.load(model_path)


def preprocess_and_predict(df_input: pd.DataFrame, artifact: dict):
    model = artifact["model"]
    imputer = artifact["imputer"]
    scaler = artifact["scaler"]
    feature_columns = artifact["feature_columns"]
    cat_cols = artifact.get("cat_cols", [])
    classes = artifact["classes"]

    df_clean = df_input.copy()
    df_clean.columns = df_clean.columns.str.strip()

    # Buang kolom Target jika ikut terunggah pada file CSV batch
    if "Target" in df_clean.columns:
        df_clean = df_clean.drop(columns=["Target"])

    # Lakukan one-hot encoding jika saat training terdapat kolom kategorikal
    existing_cat = [c for c in cat_cols if c in df_clean.columns]
    if existing_cat:
        df_clean = pd.get_dummies(df_clean, columns=existing_cat, drop_first=False)

    df_clean = df_clean.apply(pd.to_numeric, errors="coerce")

    # Selaraskan urutan dan jumlah kolom persis seperti saat training
    df_aligned = df_clean.reindex(columns=feature_columns)

    X_scaled = scaler.transform(imputer.transform(df_aligned))
    preds = model.predict(X_scaled)
    probas = model.predict_proba(X_scaled)

    proba_df = pd.DataFrame(probas, columns=[f"Prob_{c}" for c in classes])
    return preds, proba_df


# --- HEADER APLIKASI ---
st.title("🎓 Sistem Peringatan Dini Risiko Dropout Mahasiswa")
st.markdown(
    "Aplikasi berbasis **Random Forest (Tanpa PCA)** hasil tahapan **CRISP-DM** untuk "
    "mendeteksi potensi *dropout* mahasiswa secara individu maupun massal (CSV)."
)

# Muat file model .pkl
try:
    artifact = load_artifact("dropout_rf_model.pkl")
except FileNotFoundError:
    st.error(
        "File **`dropout_rf_model.pkl`** tidak ditemukan di folder yang sama dengan `app.py`. "
        "Silakan unduh `dropout_rf_model.pkl` dari Google Colab dan letakkan satu folder dengan `app.py`."
    )
    st.stop()

feature_meta = {name: (default, desc, dtype) for name, default, desc, dtype in DEFAULT_36_FEATURES}
raw_cols = artifact.get("raw_feature_columns", [f[0] for f in DEFAULT_36_FEATURES])

# --- SIDEBAR ---
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.write("**Algoritma:** Random Forest Classifier")
    st.write("**Validasi:** 10-Fold Stratified CV")
    st.write(f"**Jumlah Fitur Input:** {len(raw_cols)} atribut")
    st.write("**Kelas Target:** " + ", ".join(artifact["classes"]))
    st.divider()
    threshold = st.slider(
        "Ambang Peringatan Risiko Dropout (%)",
        min_value=10,
        max_value=90,
        value=40,
        step=5,
        help="Mahasiswa dengan probabilitas Dropout di atas ambang ini ditandai sebagai prioritas pendampingan."
    )

# --- TABS UTAMA (3 TAB SESUAI DEPLOYMENT CRISP-DM) ---
tab1, tab2, tab3 = st.tabs([
    "🧑‍🎓 1. Prediksi Individu (Real-Time)",
    "📂 2. Batch Testing (Upload CSV)",
    "📊 3. Ringkasan Evaluasi Model"
])

# ==============================================================================
# TAB 1: PREDIKSI INDIVIDU (36 FITUR)
# ==============================================================================
with tab1:
    st.subheader("Simulasi & Prediksi Risiko Mahasiswa (36 Fitur)")
    st.caption("Isi atau sesuaikan 36 atribut mahasiswa di bawah ini untuk memprediksi status dan tingkat risiko dropout.")

    with st.form("form_prediksi_individu"):
        user_inputs = {}

        # Tampilkan 36 fitur terkelompok dalam expander agar rapi dan mudah diisi
        grouped_listed = set()
        for group_title, cols in FEATURE_GROUPS.items():
            expanded_default = "Semester" in group_title or "Finansial" in group_title
            with st.expander(group_title, expanded=expanded_default):
                grid_cols = st.columns(3)
                idx_col = 0
                for col_name in cols:
                    if col_name not in raw_cols:
                        continue
                    grouped_listed.add(col_name)
                    default_val, help_text, dtype = feature_meta.get(col_name, (0, col_name, "float"))
                    with grid_cols[idx_col % 3]:
                        if dtype == "int":
                            user_inputs[col_name] = st.number_input(
                                label=col_name,
                                value=int(default_val),
                                step=1,
                                help=help_text,
                                key=f"inp_{col_name}"
                            )
                        else:
                            user_inputs[col_name] = st.number_input(
                                label=col_name,
                                value=float(default_val),
                                step=0.1,
                                format="%.2f",
                                help=help_text,
                                key=f"inp_{col_name}"
                            )
                    idx_col += 1

        # Jika ada kolom tambahan di dataset yang belum masuk grup di atas
        remaining_cols = [c for c in raw_cols if c not in grouped_listed]
        if remaining_cols:
            with st.expander("Fitur Tambahan Lainnya", expanded=False):
                grid_cols = st.columns(3)
                for idx_col, col_name in enumerate(remaining_cols):
                    with grid_cols[idx_col % 3]:
                        user_inputs[col_name] = st.number_input(
                            label=col_name,
                            value=0.0,
                            step=0.1,
                            key=f"inp_{col_name}"
                        )

        submitted = st.form_submit_button("🔍 Prediksi Risiko Mahasiswa", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([user_inputs])[raw_cols]
        preds, proba_df = preprocess_and_predict(input_df, artifact)

        pred_label = preds[0]
        prob_dropout = float(proba_df.get("Prob_Dropout", pd.Series([0.0]))[0]) * 100
        prob_enrolled = float(proba_df.get("Prob_Enrolled", pd.Series([0.0]))[0]) * 100
        prob_graduate = float(proba_df.get("Prob_Graduate", pd.Series([0.0]))[0]) * 100

        st.divider()
        st.markdown("### Hasil Analisis Prediksi")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prediksi Status Utama", pred_label)
        m2.metric("Risiko Dropout", f"{prob_dropout:.1f}%")
        m3.metric("Peluang Enrolled", f"{prob_enrolled:.1f}%")
        m4.metric("Peluang Graduate", f"{prob_graduate:.1f}%")

        if pred_label == "Dropout" or prob_dropout >= threshold:
            st.error(
                f"⚠️ **PERINGATAN DINI (RISIKO TINGGI):** Probabilitas *Dropout* sebesar **{prob_dropout:.1f}%** "
                f"(melewati ambang {threshold}%). Disarankan segera dijadwalkan konseling akademik dengan dosen wali, "
                "evaluasi kelulusan SKS semester berjalan, serta pengecekan kendala administrasi/biaya kuliah."
            )
        elif pred_label == "Enrolled":
            st.warning(
                f"🟡 **STATUS PANTAUAN (ENROLLED):** Mahasiswa diprediksi masih aktif melanjutkan studi dengan "
                f"risiko *Dropout* **{prob_dropout:.1f}%**. Pertahankan monitoring kehadiran dan progres SKS."
            )
        else:
            st.success(
                f"✅ **RISIKO RENDAH (GRADUATE):** Mahasiswa diprediksi berpeluang besar lulus tepat waktu "
                f"(**{prob_graduate:.1f}%**) dengan risiko *Dropout* rendah (**{prob_dropout:.1f}%**)."
            )

# ==============================================================================
# TAB 2: BATCH TESTING VIA UPLOAD CSV
# ==============================================================================
with tab2:
    st.subheader("Prediksi Massal Mahasiswa (Upload File CSV)")
    st.write(
        "Unggah file CSV yang berisi 36 kolom fitur mahasiswa (boleh menyertakan atau tanpa kolom `Target`). "
        "Aplikasi mendukung pemisah koma (`,`) maupun titik koma (`;`)."
    )

    # Tombol unduh template CSV 36 kolom agar mudah diuji
    template_df = pd.DataFrame([{name: default for name, default, _, _ in DEFAULT_36_FEATURES}])
    st.download_button(
        label="⬇️ Unduh Template CSV (36 Fitur)",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="template_36_fitur_mahasiswa.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Pilih file CSV data mahasiswa", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file, sep=None, engine="python")
            batch_df.columns = batch_df.columns.str.strip()

            preds, proba_df = preprocess_and_predict(batch_df, artifact)

            result_df = batch_df.copy()
            result_df.insert(0, "Prediksi_Status", preds)
            if "Prob_Dropout" in proba_df.columns:
                result_df.insert(1, "Risiko_Dropout (%)", (proba_df["Prob_Dropout"] * 100).round(2))
                result_df.insert(
                    2,
                    "Status_Peringatan",
                    np.where(
                        (result_df["Prediksi_Status"] == "Dropout") | (result_df["Risiko_Dropout (%)"] >= threshold),
                        "Prioritas Intervensi",
                        "Aman / Pantau"
                    )
                )

            total_mhs = len(result_df)
            jml_dropout = int((result_df["Prediksi_Status"] == "Dropout").sum())
            jml_prioritas = int((result_df["Status_Peringatan"] == "Prioritas Intervensi").sum()) if "Status_Peringatan" in result_df else jml_dropout

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Mahasiswa Diproses", total_mhs)
            c2.metric("Prediksi Kelas Dropout", jml_dropout)
            c3.metric(f"Prioritas Intervensi (≥ {threshold}%)", jml_prioritas)

            only_risk = st.checkbox("Tampilkan hanya mahasiswa berstatus 'Prioritas Intervensi'", value=False)
            display_df = result_df[result_df["Status_Peringatan"] == "Prioritas Intervensi"] if only_risk else result_df

            st.dataframe(display_df, use_container_width=True)

            st.download_button(
                label="📥 Unduh Hasil Prediksi Lengkap (CSV)",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_dropout.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses file CSV: {e}")

# ==============================================================================
# TAB 3: RINGKASAN EVALUASI MODEL
# ==============================================================================
with tab3:
    st.subheader("Performa Model Terbaik: Random Forest (Tanpa PCA)")
    st.write(
        "Metrik di bawah ini dihitung menggunakan **10-Fold Stratified Cross-Validation** "
        "dengan pendekatan *one-vs-rest* untuk mendeteksi kelas **`Dropout`**."
    )

    metrics_dict = artifact.get("metrics_no_pca", {})
    if metrics_dict:
        cols_m = st.columns(len(metrics_dict))
        for col, (m_name, m_val) in zip(cols_m, metrics_dict.items()):
            col.metric(m_name, f"{m_val:.4f}")

    st.divider()
    col_cm, col_note = st.columns([1.1, 1])

    with col_cm:
        st.markdown("**Confusion Matrix (Out-of-Fold 10-Fold CV)**")
        cm_data = artifact.get("confusion_matrix_no_pca")
        if cm_data is not None:
            cm_arr = np.array(cm_data)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm_arr,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Bukan Dropout (0)", "Dropout (1)"],
                yticklabels=["Bukan Dropout (0)", "Dropout (1)"],
                ax=ax,
            )
            ax.set_xlabel("Prediksi Model")
            ax.set_ylabel("Status Aktual")
            ax.set_title("Confusion Matrix — Kelas Dropout")
            st.pyplot(fig)

    with col_note:
        st.markdown("**Catatan Keputusan Model (CRISP-DM)**")
        st.info(
            "1. **Tanpa PCA Lebih Unggul:** Menggunakan seluruh 36 fitur asli mempertahankan informasi "
            "akademik semester 1 & 2 serta status finansial mahasiswa secara utuh.\n\n"
            "2. **Bebas Data Leakage:** Imputasi nilai kosong (`median`) dan penskalaan (`StandardScaler`) "
            "dipelajari hanya dari data latih sebelum diterapkan ke data uji.\n\n"
            "3. **Rekomendasi Operasional:** Gunakan ambang risiko pada sidebar (default 40%) untuk menyaring "
            "mahasiswa yang membutuhkan pendampingan dosen wali lebih awal."
        )
