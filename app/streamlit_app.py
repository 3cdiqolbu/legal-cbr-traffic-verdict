import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.retriever import CaseRetriever

st.set_page_config(
    page_title="Legal CBR — Analisis Putusan Lalu Lintas",
    page_icon="⚖️",
    layout="wide",
)

CASES_PATH = ROOT_DIR / "data/processed/cases_v2.csv"
BENCHMARK_PATH = ROOT_DIR / "data/eval/benchmark_results.csv"

PRESET_QUERIES = {
    "Pilih contoh kronologi...": "",
    "Kecepatan tinggi & korban meninggal (Pasal 310 ayat 4)": (
        "Pasal 310 ayat (4). Terdakwa mengemudikan kendaraan mobil dengan kecepatan tinggi "
        "dan kurang hati-hati saat mendahului di jalan raya sehingga menabrak pengendara "
        "sepeda motor dari arah berlawanan yang mengakibatkan korban meninggal dunia."
    ),
    "Mengantuk / microsleep & luka berat (Pasal 310 ayat 3)": (
        "Pasal 310 ayat (3). Terdakwa mengemudikan truk dalam kondisi mengantuk sehingga "
        "kendaraan oleng ke jalur kiri dan menabrak pengendara sepeda motor hingga korban "
        "mengalami patah tulang dan luka berat."
    ),
    "Rem blong & luka ringan / kerugian materiil (Pasal 310 ayat 2)": (
        "Pasal 310 ayat (2). Kendaraan yang dikemudikan terdakwa mengalami kegagalan rem "
        "pada jalan menurun sehingga menabrak bagian belakang kendaraan di depannya yang "
        "mengakibatkan korban luka ringan dan kerusakan kendaraan."
    ),
}


@st.cache_data
def load_cases() -> pd.DataFrame:
    return pd.read_csv(CASES_PATH)


@st.cache_resource
def load_retriever(engine: str) -> CaseRetriever:
    df = load_cases()
    return CaseRetriever(engine=engine, text_col="feature_text", target_col="kategori_hukuman").fit(
        df, cache_dir=str(ROOT_DIR / "models"), use_cache=True
    )


st.title("⚖️ Legal Case-Based Reasoning: Analisis Putusan Lalu Lintas")
st.caption(
    "Penelusuran preseden dan estimasi tingkat hukuman pidana berbasis putusan "
    "PN Kepanjen, PN Malang, dan PN Surabaya (Pasal 310 UU No. 22/2009 LLAJ)."
)

if not CASES_PATH.exists():
    st.error(
        "Dataset `data/processed/cases_v2.csv` belum tersedia. "
        "Jalankan `python run_pipeline.py` di terminal terlebih dahulu."
    )
    st.stop()

with st.sidebar:
    st.header("Konfigurasi Model")
    engine_label = st.radio(
        "Engine Representasi Teks",
        ["TF-IDF Refined (ID Legal Stopwords)", "IndoBERT (indobert-base-p1)"],
    )
    engine_key = "tfidf" if "TF-IDF" in engine_label else "indobert"
    top_k = st.slider("Jumlah Kasus Preseden (Top-K)", min_value=1, max_value=5, value=5)
    voting_mode = st.selectbox("Metode Reuse / Voting", ["weighted", "majority"])
    use_class_weight = st.checkbox("Aktifkan Inverse Class Weighting", value=False)

    st.divider()
    st.info(
        "**Disclaimer:** Seluruh data bersumber dari Direktori Putusan Mahkamah Agung RI "
        "(dokumen publik) dengan identitas terdakwa disamarkan. Aplikasi ini adalah alat bantu "
        "penelusuran preseden (*decision support*), bukan nasihat hukum."
    )

tab_demo, tab_eval = st.tabs(["🔍 Analisis Kasus Baru", "📊 Basis Kasus & Benchmark"])

with tab_demo:
    preset_choice = st.selectbox("Gunakan Skenario Uji Cepat:", list(PRESET_QUERIES.keys()))
    query_text = st.text_area(
        "Masukkan Kronologi & Pasal Kasus Baru:",
        value=PRESET_QUERIES[preset_choice],
        height=130,
        placeholder="Tuliskan kronologi kecelakaan, unsur kelalaian, dampak korban, dan pasal terkait...",
    )

    if st.button("Analisis & Cari Preseden", type="primary"):
        if not query_text.strip():
            st.warning("Silakan masukkan kronologi kasus terlebih dahulu.")
        else:
            with st.spinner(f"Menjalankan retrieval dengan {engine_label}..."):
                retriever = load_retriever(engine_key)
                result = retriever.predict(
                    query_text,
                    k=top_k,
                    mode=voting_mode,
                    use_class_weight=use_class_weight,
                )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Kategori Hukuman", result["predicted_tier"])
            c2.metric("Estimasi Durasi", f"{result['predicted_months']:.1f} bulan")
            c3.metric("Confidence Score", f"{result['confidence'] * 100:.1f}%")
            c4.metric("Rata-rata Similarity", f"{result['mean_top_k_similarity']:.3f}")

            st.subheader("Skor Kemiripan Kasus Preseden (Top-K)")
            chart_df = pd.DataFrame(
                [
                    {
                        "Kasus": r["nomor_perkara"] or r["case_id"],
                        "Cosine Similarity": round(r["similarity"], 4),
                    }
                    for r in result["references"]
                ]
            ).set_index("Kasus")
            st.bar_chart(chart_df["Cosine Similarity"])

            st.subheader("Detail Preseden Putusan Terdekat")
            for idx, ref in enumerate(result["references"], 1):
                header = (
                    f"#{idx} | {ref['nomor_perkara'] or ref['case_id']} — "
                    f"{ref['kategori_hukuman']} ({ref['durasi_penjara']}) | Sim: {ref['similarity']:.3f}"
                )
                with st.expander(header, expanded=(idx == 1)):
                    st.markdown(f"**Tanggal Putusan:** {ref['tanggal'] or '-'}")
                    st.markdown(f"**Pasal:** {ref['pasal'] or '-'}")
                    st.markdown(f"**Durasi Penjara:** {ref['durasi_penjara']} ({ref['durasi_bulan']:.0f} bulan)")
                    st.markdown(f"**Ringkasan Fakta:** {ref['ringkasan_fakta'][:600]}...")
                    st.markdown(f"**Cuplikan Amar Putusan:** {ref['amar_putusan'][:600]}...")

with tab_eval:
    df_cases = load_cases()
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader(f"Distribusi Kategori Hukuman ({len(df_cases)} Kasus Valid)")
        st.bar_chart(df_cases["kategori_hukuman"].value_counts())
    with col_right:
        st.subheader("Sebaran Durasi Penjara (Bulan)")
        st.bar_chart(df_cases.set_index("case_id")["durasi_bulan"].sort_values())

    if BENCHMARK_PATH.exists():
        st.subheader("Hasil Benchmark LOOCV (TF-IDF vs IndoBERT)")
        st.dataframe(pd.read_csv(BENCHMARK_PATH), use_container_width=True, hide_index=True)
    else:
        st.info("Jalankan `python -m src.benchmark` untuk menampilkan tabel hasil benchmark LOOCV.")

    st.subheader("Eksplorasi Data Kasus Terstruktur")
    cols_show = ["case_id", "nomor_perkara", "tanggal", "pasal", "kategori_hukuman", "durasi_penjara", "durasi_bulan"]
    st.dataframe(df_cases[cols_show], use_container_width=True, hide_index=True)