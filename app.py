import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_curve,
)

st.set_page_config(
    page_title="Klasifikasi Risiko Dropout Mahasiswa (CRISP-DM)",
    layout="wide",
)

POSITIVE_CLASS = "Dropout"
ENGINEERED_COLS = [
    "S1_approved_ratio",
    "S2_approved_ratio",
    "overall_grade_avg",
    "grade_trend",
    "financial_risk_score",
]


def perform_feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan fitur turunan berbasis domain akademik & finansial."""
    df_out = data.copy()

    df_out["S1_approved_ratio"] = np.where(
        df_out["Curricular units 1st sem (enrolled)"] > 0,
        df_out["Curricular units 1st sem (approved)"] / df_out["Curricular units 1st sem (enrolled)"],
        0.0,
    )
    df_out["S2_approved_ratio"] = np.where(
        df_out["Curricular units 2nd sem (enrolled)"] > 0,
        df_out["Curricular units 2nd sem (approved)"] / df_out["Curricular units 2nd sem (enrolled)"],
        0.0,
    )
    df_out["overall_grade_avg"] = (
        df_out["Curricular units 1st sem (grade)"] + df_out["Curricular units 2nd sem (grade)"]
    ) / 2.0
    df_out["grade_trend"] = (
        df_out["Curricular units 2nd sem (grade)"] - df_out["Curricular units 1st sem (grade)"]
    )
    df_out["financial_risk_score"] = (
        df_out["Debtor"].astype(int) + (1 - df_out["Tuition fees up to date"].astype(int))
    )
    return df_out


@st.cache_data
def load_and_prepare_dataset(file_bytes: bytes | None, default_path: str):
    if file_bytes is not None:
        import io
        df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
    else:
        df = pd.read_csv(default_path, sep=None, engine="python")

    df.columns = df.columns.str.strip()
    target_matches = [c for c in df.columns if c.lower() == "target"]
    if not target_matches:
        raise ValueError("Kolom target ('target' / 'Target') tidak ditemukan pada dataset.")
    target_col = target_matches[0]

    X_raw = df.drop(columns=[target_col]).copy()
    y_raw = df[target_col].astype(str).str.strip().copy()

    cat_cols = X_raw.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        X_processed = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False)
    else:
        X_processed = X_raw.copy()

    X_processed = X_processed.apply(pd.to_numeric, errors="coerce")
    X_engineered = perform_feature_engineering(X_processed)

    classes = np.array(sorted(y_raw.unique()))
    if POSITIVE_CLASS not in classes:
        raise ValueError(f"Kelas '{POSITIVE_CLASS}' tidak ditemukan pada target: {classes.tolist()}")
    pos_idx = int(np.where(classes == POSITIVE_CLASS)[0][0])

    temp_imp = SimpleImputer(strategy="median").fit_transform(X_processed)
    temp_scl = StandardScaler().fit_transform(temp_imp)
    temp_pca = PCA(n_components=2, random_state=42).fit(temp_scl)

    pca_info = {
        "explained_variance_ratio": temp_pca.explained_variance_ratio_,
        "total_variance_pct": float(temp_pca.explained_variance_ratio_.sum() * 100),
    }

    return df, target_col, X_processed, X_engineered, y_raw, classes, pos_idx, pca_info


def run_multiclass_cv(X_df: pd.DataFrame, y_series: pd.Series, classes: np.ndarray, pos_idx: int, cv: StratifiedKFold, rf_params: dict, use_pca: bool = False, n_components: int = 2):
    """Menjalankan 10-Fold Stratified CV multi-kelas dengan evaluasi one-vs-rest untuk Dropout."""
    oof_pred = np.empty(len(y_series), dtype=object)
    oof_proba = np.zeros((len(y_series), len(classes)), dtype=float)
    base_rf = RandomForestClassifier(**rf_params)

    for train_idx, val_idx in cv.split(X_df, y_series):
        X_tr, X_va = X_df.iloc[train_idx], X_df.iloc[val_idx]
        y_tr = y_series.iloc[train_idx]

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        X_tr_prep = scaler.fit_transform(imputer.fit_transform(X_tr))
        X_va_prep = scaler.transform(imputer.transform(X_va))

        if use_pca:
            pca = PCA(n_components=n_components, random_state=42)
            X_tr_prep = pca.fit_transform(X_tr_prep)
            X_va_prep = pca.transform(X_va_prep)

        model = clone(base_rf)
        model.fit(X_tr_prep, y_tr)

        pred_va = model.predict(X_va_prep)
        proba_va = model.predict_proba(X_va_prep)

        col_map = {cls_name: idx for idx, cls_name in enumerate(model.classes_)}
        aligned_proba = np.zeros((len(val_idx), len(classes)), dtype=float)
        for c_idx, cls_name in enumerate(classes):
            if cls_name in col_map:
                aligned_proba[:, c_idx] = proba_va[:, col_map[cls_name]]

        oof_pred[val_idx] = pred_va
        oof_proba[val_idx] = aligned_proba

    y_bin_all = (y_series.values == POSITIVE_CLASS).astype(int)
    oof_pred_bin = (oof_pred == POSITIVE_CLASS).astype(int)
    oof_proba_pos = oof_proba[:, pos_idx]

    metrics = {
        "AUC": roc_auc_score(y_bin_all, oof_proba_pos),
        "Accuracy": accuracy_score(y_bin_all, oof_pred_bin),
        "F1 Score": f1_score(y_bin_all, oof_pred_bin, zero_division=0),
        "Precision": precision_score(y_bin_all, oof_pred_bin, zero_division=0),
        "Recall": recall_score(y_bin_all, oof_pred_bin, zero_division=0),
        "MCC": matthews_corrcoef(y_bin_all, oof_pred_bin),
    }
    return metrics, oof_proba_pos, oof_pred_bin, y_bin_all, oof_proba


def evaluate_pipeline_cv(pipeline: Pipeline, X_df: pd.DataFrame, y_series: pd.Series, cv: StratifiedKFold):
    """Mengevaluasi pipeline biner (Dropout vs Non-Dropout) di dalam Cross-Validation."""
    oof_proba_pos = np.zeros(len(y_series), dtype=float)
    oof_pred_bin = np.zeros(len(y_series), dtype=int)
    y_bin = (y_series.values == POSITIVE_CLASS).astype(int)

    for train_idx, val_idx in cv.split(X_df, y_series):
        X_tr, X_va = X_df.iloc[train_idx], X_df.iloc[val_idx]
        y_tr = y_series.iloc[train_idx]
        y_tr_bin = (y_tr.values == POSITIVE_CLASS).astype(int)

        pipe_fold = clone(pipeline)
        pipe_fold.fit(X_tr, y_tr_bin)

        oof_proba_pos[val_idx] = pipe_fold.predict_proba(X_va)[:, 1]
        oof_pred_bin[val_idx] = pipe_fold.predict(X_va)

    metrics = {
        "AUC": roc_auc_score(y_bin, oof_proba_pos),
        "Accuracy": accuracy_score(y_bin, oof_pred_bin),
        "F1 Score": f1_score(y_bin, oof_pred_bin, zero_division=0),
        "Precision": precision_score(y_bin, oof_pred_bin, zero_division=0),
        "Recall": recall_score(y_bin, oof_pred_bin, zero_division=0),
        "MCC": matthews_corrcoef(y_bin, oof_pred_bin),
    }
    return metrics, oof_proba_pos, oof_pred_bin, y_bin


@st.cache_resource
def fit_full_model(X_df: pd.DataFrame, y_series: pd.Series, scheme: str, rf_params: dict, rf_tuned_params: dict):
    """Melatih model penuh pada seluruh data untuk simulasi prediksi mahasiswa."""
    if scheme == "Baseline RF (No PCA)":
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(**rf_params)),
        ])
        pipe.fit(X_df, y_series)
        return pipe, "multiclass"

    if scheme == "Baseline RF + PCA (2D)":
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=2, random_state=42)),
            ("rf", RandomForestClassifier(**rf_params)),
        ])
        pipe.fit(X_df, y_series)
        return pipe, "multiclass"

    if scheme == "RF + Feature Engineering":
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(**rf_params)),
        ])
        y_bin = (y_series.values == POSITIVE_CLASS).astype(int)
        pipe.fit(X_df, y_bin)
        return pipe, "binary"

    if scheme == "RF Tuned + FE":
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(**rf_tuned_params)),
        ])
        y_bin = (y_series.values == POSITIVE_CLASS).astype(int)
        pipe.fit(X_df, y_bin)
        return pipe, "binary"

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("hgb", HistGradientBoostingClassifier(random_state=42, class_weight="balanced")),
    ])
    y_bin = (y_series.values == POSITIVE_CLASS).astype(int)
    pipe.fit(X_df, y_bin)
    return pipe, "binary"


st.title("Klasifikasi Risiko Dropout Mahasiswa (CRISP-DM)")
st.caption("Evaluasi 10-Fold Stratified CV: Random Forest Tanpa PCA vs PCA (2D), Feature Engineering, Tuning & HistGradientBoosting")

with st.sidebar:
    st.header("1. Sumber Dataset")
    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    default_path = st.text_input(
        "Path CSV Lokal (jika tidak upload)",
        value="sample_data/students_dropout_academic_success.csv",
    )

    st.header("2. Konfigurasi CV & Model")
    n_splits = st.slider("Jumlah Fold (StratifiedKFold)", min_value=5, max_value=10, value=10)
    random_state = st.number_input("Random State", min_value=0, max_value=999, value=42, step=1)
    n_estimators_base = st.number_input("Baseline RF n_estimators", min_value=10, max_value=300, value=10, step=10)
    n_estimators_tuned = st.number_input("Tuned RF n_estimators", min_value=50, max_value=500, value=100, step=25)
    max_depth_tuned = st.number_input("Tuned RF max_depth", min_value=3, max_value=30, value=12, step=1)

try:
    df, target_col, X_processed, X_engineered, y_raw, classes, pos_idx, pca_info = load_and_prepare_dataset(
        uploaded_file.getvalue() if uploaded_file else None,
        default_path,
    )
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

cv = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(random_state))
rf_params = dict(
    n_estimators=int(n_estimators_base),
    max_features=None,
    max_depth=None,
    min_samples_split=5,
    random_state=int(random_state),
    n_jobs=-1,
)
rf_tuned_params = dict(
    n_estimators=int(n_estimators_tuned),
    max_depth=int(max_depth_tuned),
    min_samples_split=10,
    class_weight="balanced",
    random_state=int(random_state),
    n_jobs=-1,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Data & Feature Engineering",
    "Evaluasi Baseline (Tanpa PCA vs PCA 2D)",
    "5 Skema Eksperimen & Tuning",
    "Simulasi Prediksi Mahasiswa",
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Baris", f"{df.shape[0]:,}")
    c2.metric("Fitur Awal (Processed)", f"{X_processed.shape[1]}")
    c3.metric("Fitur Setelah FE", f"{X_engineered.shape[1]}")
    c4.metric("Varians PCA 2D", f"{pca_info['total_variance_pct']:.2f}%")

    st.write(
        "Explained variance ratio PCA (2 komponen):",
        np.round(pca_info["explained_variance_ratio"], 4).tolist(),
    )
    st.write(f"Missing values: {int(df.isna().sum().sum())} | Baris duplikat: {int(df.duplicated().sum())}")

    col_left, col_right = st.columns([1, 1.4])
    with col_left:
        st.subheader(f"Distribusi Kelas Target ('{target_col}')")
        dist_df = pd.DataFrame({
            "Jumlah": y_raw.value_counts(),
            "Persentase (%)": (y_raw.value_counts(normalize=True) * 100).round(2),
        })
        st.dataframe(dist_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        order = y_raw.value_counts().index
        sns.countplot(x=y_raw, order=order, hue=y_raw, palette="viridis", legend=False, ax=ax)
        ax.set_title("Distribusi Kelas Target Mahasiswa")
        ax.set_xlabel("Kelas Target")
        ax.set_ylabel("Jumlah Mahasiswa")
        for container in ax.containers:
            ax.bar_label(container, fmt="%d", padding=3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Sampel Fitur Hasil Feature Engineering (5 Baris Pertama)")
        st.dataframe(X_engineered[ENGINEERED_COLS].head(), use_container_width=True)
        st.subheader("Statistik Deskriptif Fitur Numerik")
        st.dataframe(df.describe().T, use_container_width=True)

with tab2:
    st.subheader("Evaluasi Baseline Multi-Kelas (One-vs-Rest Kelas: Dropout)")
    m_no_pca, proba_no_pca, pred_no_pca, y_bin_base, _ = run_multiclass_cv(
        X_processed, y_raw, classes, pos_idx, cv, rf_params, use_pca=False
    )
    m_pca, proba_pca, pred_pca, _, _ = run_multiclass_cv(
        X_processed, y_raw, classes, pos_idx, cv, rf_params, use_pca=True, n_components=2
    )

    base_comp = pd.DataFrame({
        "Random Forest (Tanpa PCA)": m_no_pca,
        "Random Forest + PCA (2 Komponen)": m_pca,
    }).T
    st.dataframe(base_comp.round(4), use_container_width=True)

    col_cm, col_roc = st.columns(2)
    with col_cm:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, pred_b, title in [
            (axes[0], pred_no_pca, "RF Tanpa PCA"),
            (axes[1], pred_pca, "RF + PCA (2D)"),
        ]:
            cm = confusion_matrix(y_bin_base, pred_b)
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
            ax.set_title(f"Confusion Matrix - {title}")
            ax.set_xlabel("Prediksi (1=Dropout)")
            ax.set_ylabel("Aktual (1=Dropout)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_roc:
        fig, ax = plt.subplots(figsize=(6, 4))
        for proba_b, label in [
            (proba_no_pca, f"RF Tanpa PCA (AUC={m_no_pca['AUC']:.4f})"),
            (proba_pca, f"RF + PCA 2D (AUC={m_pca['AUC']:.4f})"),
        ]:
            fpr, tpr, _ = roc_curve(y_bin_base, proba_b)
            ax.plot(fpr, tpr, label=label)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title("ROC Curve - Kelas Dropout (One-vs-Rest)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    st.subheader("Perbandingan 5 Skema Eksperimen (Kelas: Dropout)")

    pipe_1 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(**rf_params)),
    ])
    pipe_2 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=2, random_state=int(random_state))),
        ("rf", RandomForestClassifier(**rf_params)),
    ])
    pipe_3 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(**rf_params)),
    ])
    pipe_4 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(**rf_tuned_params)),
    ])
    pipe_5 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("hgb", HistGradientBoostingClassifier(random_state=int(random_state), class_weight="balanced")),
    ])

    exp_results = {
        "Baseline RF (No PCA)": evaluate_pipeline_cv(pipe_1, X_processed, y_raw, cv),
        "Baseline RF + PCA (2D)": evaluate_pipeline_cv(pipe_2, X_processed, y_raw, cv),
        "RF + Feature Engineering": evaluate_pipeline_cv(pipe_3, X_engineered, y_raw, cv),
        "RF Tuned + FE": evaluate_pipeline_cv(pipe_4, X_engineered, y_raw, cv),
        "HistGradientBoosting (Benchmark)": evaluate_pipeline_cv(pipe_5, X_engineered, y_raw, cv),
    }

    comp_5 = pd.DataFrame({k: v[0] for k, v in exp_results.items()}).T
    st.dataframe(comp_5.round(4), use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (_, proba_pos, _, y_b) in exp_results.items():
        fpr, tpr, _ = roc_curve(y_b, proba_pos)
        auc_val = comp_5.loc[name, "AUC"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("Perbandingan ROC Curve 5 Skema Eksperimen")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab4:
    st.subheader("Simulasi Prediksi Risiko Dropout Mahasiswa")
    selected_scheme = st.selectbox(
        "Pilih Model untuk Simulasi",
        list(exp_results.keys()),
        index=3,
    )

    use_fe_input = selected_scheme in [
        "RF + Feature Engineering",
        "RF Tuned + FE",
        "HistGradientBoosting (Benchmark)",
    ]
    X_ref = X_engineered if use_fe_input else X_processed

    sample_idx = st.slider("Ambil Nilai Awal dari Baris Dataset ke-", 0, len(X_processed) - 1, 0)
    base_row = X_processed.iloc[[sample_idx]].copy()

    key_input_cols = [
        "Tuition fees up to date",
        "Debtor",
        "Scholarship holder",
        "Age at enrollment",
        "Admission grade",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
    ]
    available_key_cols = [c for c in key_input_cols if c in base_row.columns]

    input_vals = {}
    cols_ui = st.columns(3)
    for idx_c, col_name in enumerate(available_key_cols):
        default_val = float(base_row[col_name].iloc[0])
        is_int = pd.api.types.is_integer_dtype(X_processed[col_name])
        with cols_ui[idx_c % 3]:
            if is_int:
                input_vals[col_name] = st.number_input(
                    col_name, value=int(round(default_val)), step=1, key=f"sim_{col_name}"
                )
            else:
                input_vals[col_name] = st.number_input(
                    col_name, value=float(default_val), step=0.1, key=f"sim_{col_name}"
                )

    sim_base = base_row.copy()
    for col_name, val in input_vals.items():
        sim_base[col_name] = val

    sim_final = perform_feature_engineering(sim_base) if use_fe_input else sim_base
    sim_final = sim_final[X_ref.columns]

    fitted_model, mode = fit_full_model(
        X_ref, y_raw, selected_scheme, rf_params, rf_tuned_params
    )

    if st.button("Prediksi Risiko", type="primary"):
        if mode == "multiclass":
            proba_all = fitted_model.predict_proba(sim_final)[0]
            col_m = {c: i for i, c in enumerate(fitted_model.classes_)}
            dropout_prob = float(proba_all[col_m[POSITIVE_CLASS]]) if POSITIVE_CLASS in col_m else 0.0
            pred_label = str(fitted_model.predict(sim_final)[0])
            st.success(f"Prediksi Kelas: **{pred_label}** | Probabilitas `Dropout`: **{dropout_prob:.2%}**")
            proba_table = pd.DataFrame({
                "Kelas": fitted_model.classes_,
                "Probabilitas": np.round(proba_all, 4),
            })
            st.dataframe(proba_table, use_container_width=True)
        else:
            dropout_prob = float(fitted_model.predict_proba(sim_final)[0, 1])
            pred_bin = int(fitted_model.predict(sim_final)[0])
            label_txt = "Dropout (Berisiko Tinggi)" if pred_bin == 1 else "Non-Dropout"
            st.success(f"Prediksi: **{label_txt}** | Probabilitas `Dropout`: **{dropout_prob:.2%}**")

        if use_fe_input:
            st.caption("Nilai fitur turunan yang dihitung otomatis dari input:")
            st.dataframe(sim_final[ENGINEERED_COLS], use_container_width=True)
