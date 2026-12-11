from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import normalize_for_tfidf
from src.retriever import IndoBERTEncoder


def summarize_metrics(
    y_true: list,
    y_pred: list,
    m_true: list,
    m_pred: list,
    mean_sim: float,
    name: str,
    k: int,
) -> dict:
    return {
        "Model": name,
        "K": k,
        "Accuracy (%)": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision W (%)": round(
            precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100, 2
        ),
        "Recall W (%)": round(
            recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100, 2
        ),
        "F1 Weighted (%)": round(
            f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100, 2
        ),
        "F1 Macro (%)": round(
            f1_score(y_true, y_pred, average="macro", zero_division=0) * 100, 2
        ),
        "MAE (Bulan)": round(mean_absolute_error(m_true, m_pred), 2),
        "Avg Top-K Sim": round(mean_sim, 4),
    }


def predict_from_sims(
    sims: np.ndarray,
    train_labels: list,
    train_months: list,
    k: int = 3,
) -> tuple[str, float, float]:
    top_k = sims.argsort()[-k:][::-1]
    scores = {}
    weights, months = [], []

    for idx in top_k:
        sim = max(float(sims[idx]), 1e-6)
        lbl = train_labels[idx]
        scores[lbl] = scores.get(lbl, 0.0) + sim
        weights.append(sim)
        months.append(float(train_months[idx]))

    pred_tier = max(scores, key=scores.get)
    pred_months = float(np.sum(np.array(weights) * np.array(months)) / np.sum(weights))
    return pred_tier, pred_months, float(np.mean(sims[top_k]))


def loocv_tfidf(df: pd.DataFrame, text_col: str, mode: str, k: int = 3) -> tuple[dict, str]:
    y_true = df["kategori_hukuman"].tolist()
    m_true = df["durasi_bulan"].astype(float).tolist()
    y_pred, m_pred, top_sims = [], [], []
    raw_texts = df[text_col].fillna("").tolist()

    for i in range(len(df)):
        train_texts = [raw_texts[j] for j in range(len(df)) if j != i]
        train_labels = [y_true[j] for j in range(len(df)) if j != i]
        train_months = [m_true[j] for j in range(len(df)) if j != i]
        test_text = raw_texts[i]

        if mode == "baseline_v1":
            vec = TfidfVectorizer(stop_words="english")
            X_train = vec.fit_transform(train_texts)
            X_test = vec.transform([test_text])
        else:
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.9)
            X_train = vec.fit_transform([normalize_for_tfidf(t) for t in train_texts])
            X_test = vec.transform([normalize_for_tfidf(test_text)])

        sims = cosine_similarity(X_test, X_train).flatten()
        pred_t, pred_m, mean_s = predict_from_sims(sims, train_labels, train_months, k=k)
        y_pred.append(pred_t)
        m_pred.append(pred_m)
        top_sims.append(mean_s)

    name = (
        "TF-IDF Baseline (EN Stopwords)"
        if mode == "baseline_v1"
        else "TF-IDF Refined (ID Legal Stopwords + Pasal)"
    )
    metrics = summarize_metrics(y_true, y_pred, m_true, m_pred, float(np.mean(top_sims)), name, k)
    report = classification_report(y_true, y_pred, zero_division=0)
    return metrics, report


def loocv_indobert_from_embeddings(
    embeddings: np.ndarray,
    y_true: list,
    m_true: list,
    k: int = 3,
) -> tuple[dict, str]:
    y_pred, m_pred, top_sims = [], [], []
    for i in range(len(y_true)):
        mask = np.arange(len(y_true)) != i
        train_emb = embeddings[mask]
        train_labels = [y_true[j] for j in range(len(y_true)) if j != i]
        train_months = [m_true[j] for j in range(len(y_true)) if j != i]

        sims = cosine_similarity(embeddings[i : i + 1], train_emb).flatten()
        pred_t, pred_m, mean_s = predict_from_sims(sims, train_labels, train_months, k=k)
        y_pred.append(pred_t)
        m_pred.append(pred_m)
        top_sims.append(mean_s)

    metrics = summarize_metrics(
        y_true, y_pred, m_true, m_pred, float(np.mean(top_sims)), "IndoBERT (indobert-base-p1)", k
    )
    report = classification_report(y_true, y_pred, zero_division=0)
    return metrics, report


def run_benchmark(
    csv_path: str = "data/processed/cases_v2.csv",
    include_indobert: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    y_true = df["kategori_hukuman"].tolist()
    m_true = df["durasi_bulan"].astype(float).tolist()

    embeddings = None
    if include_indobert:
        print("\n[Tahap 3] Menghitung embedding IndoBERT (indobenchmark/indobert-base-p1)...")
        encoder = IndoBERTEncoder()
        embeddings = encoder.encode(df["feature_text"].fillna("").tolist())
        Path("models").mkdir(exist_ok=True)
        np.save("models/indobert_embeddings.npy", embeddings)
        print("  -> Embedding tersimpan di 'models/indobert_embeddings.npy'.")

    results = []
    report_blocks = []

    for k in [3, 5]:
        m_base, r_base = loocv_tfidf(df, "ringkasan_fakta", mode="baseline_v1", k=k)
        m_ref, r_ref = loocv_tfidf(df, "feature_text", mode="refined_v2", k=k)
        results.extend([m_base, m_ref])
        report_blocks.append(f"=== {m_base['Model']} (K={k}) ===\n{r_base}")
        report_blocks.append(f"=== {m_ref['Model']} (K={k}) ===\n{r_ref}")

        if include_indobert and embeddings is not None:
            m_bert, r_bert = loocv_indobert_from_embeddings(embeddings, y_true, m_true, k=k)
            results.append(m_bert)
            report_blocks.append(f"=== {m_bert['Model']} (K={k}) ===\n{r_bert}")

    res_df = pd.DataFrame(results)
    eval_dir = Path("data/eval")
    eval_dir.mkdir(parents=True, exist_ok=True)

    res_df.to_csv(eval_dir / "benchmark_results.csv", index=False)
    (eval_dir / "classification_reports.txt").write_text("\n\n".join(report_blocks), encoding="utf-8")

    print(f"\n=== HASIL BENCHMARK LOOCV ({len(df)} PUTUSAN LLAJ VALID) ===")
    print(res_df.to_string(index=False))
    print("\nFile evaluasi tersimpan di 'data/eval/benchmark_results.csv'.")
    return res_df


if __name__ == "__main__":
    run_benchmark()