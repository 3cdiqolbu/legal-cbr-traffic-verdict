from collections import Counter
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer

from src.preprocessing import normalize_for_tfidf


class IndoBERTEncoder:
    """Wrapper IndoBERT dengan attention-masked mean pooling dan normalisasi L2."""

    def __init__(self, model_name: str = "indobenchmark/indobert-base-p1", max_length: int = 256):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.model(**encoded)
            token_embeddings = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()

            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_pooled = summed / counts

            normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
            all_embeddings.append(normalized.cpu().numpy())

        return np.vstack(all_embeddings)


class CaseRetriever:
    """Engine CBR untuk retrieval preseden & prediksi tingkat/durasi hukuman (TF-IDF / IndoBERT)."""

    def __init__(
        self,
        engine: str = "tfidf",
        text_col: str = "feature_text",
        target_col: str = "kategori_hukuman",
    ):
        if engine not in {"tfidf", "indobert"}:
            raise ValueError("Parameter 'engine' harus 'tfidf' atau 'indobert'.")
        self.engine = engine
        self.text_col = text_col
        self.target_col = target_col
        self.df = None
        self.vectorizer = None
        self.encoder = None
        self.matrix = None
        self.class_weights = {}

    def fit(self, df: pd.DataFrame, cache_dir: str = "models", use_cache: bool = True):
        self.df = df.reset_index(drop=True).copy()
        texts = self.df[self.text_col].fillna("").tolist()

        counts = Counter(self.df[self.target_col])
        total = len(self.df)
        n_classes = len(counts)
        self.class_weights = {cls: total / (n_classes * cnt) for cls, cnt in counts.items()}

        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)

        if self.engine == "tfidf":
            norm_texts = [normalize_for_tfidf(t) for t in texts]
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.9)
            self.matrix = self.vectorizer.fit_transform(norm_texts)
            joblib.dump(self.vectorizer, cache_path / "tfidf_vectorizer.joblib")
        else:
            self.encoder = IndoBERTEncoder()
            emb_file = cache_path / "indobert_embeddings.npy"
            if use_cache and emb_file.exists():
                cached = np.load(emb_file)
                if cached.shape[0] == len(texts):
                    self.matrix = cached
                    return self
            self.matrix = self.encoder.encode(texts)
            np.save(emb_file, self.matrix)

        return self

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        k = min(k, len(self.df))
        if self.engine == "tfidf":
            q_vec = self.vectorizer.transform([normalize_for_tfidf(query)])
        else:
            q_vec = self.encoder.encode([query])

        sims = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = sims.argsort()[-k:][::-1]

        results = []
        for idx in top_idx:
            row = self.df.iloc[idx]
            results.append(
                {
                    "case_id": row["case_id"],
                    "nomor_perkara": row.get("nomor_perkara", ""),
                    "tanggal": row.get("tanggal", ""),
                    "pasal": row.get("pasal", ""),
                    "vonis": row.get("vonis", "Penjara"),
                    "kategori_hukuman": row[self.target_col],
                    "durasi_penjara": row.get("durasi_penjara", "-"),
                    "durasi_bulan": float(row["durasi_bulan"]) if pd.notna(row.get("durasi_bulan")) else None,
                    "amar_putusan": row.get("amar_putusan", ""),
                    "ringkasan_fakta": row.get("ringkasan_fakta", ""),
                    "similarity": float(sims[idx]),
                }
            )
        return results

    def predict(
        self,
        query: str,
        k: int = 3,
        mode: str = "weighted",
        use_class_weight: bool = False,
    ) -> dict:
        refs = self.retrieve(query, k=k)
        scores = {}

        if mode == "majority":
            counts = Counter(r["kategori_hukuman"] for r in refs)
            pred_tier = counts.most_common(1)[0][0]
            confidence = counts[pred_tier] / len(refs)
            scores = dict(counts)
        else:
            for r in refs:
                lbl = r["kategori_hukuman"]
                w = self.class_weights.get(lbl, 1.0) if use_class_weight else 1.0
                scores[lbl] = scores.get(lbl, 0.0) + (max(r["similarity"], 1e-6) * w)
            pred_tier = max(scores, key=scores.get)
            total_score = sum(scores.values())
            confidence = scores[pred_tier] / total_score if total_score > 0 else 0.0

        # Estimasi durasi penjara (bulan) menggunakan rata-rata tertimbang cosine similarity
        valid_refs = [r for r in refs if r["durasi_bulan"] is not None]
        if valid_refs:
            weights = np.array([max(r["similarity"], 1e-6) for r in valid_refs])
            durations = np.array([r["durasi_bulan"] for r in valid_refs])
            pred_months = float(np.sum(weights * durations) / np.sum(weights))
        else:
            pred_months = 0.0

        return {
            "predicted_tier": pred_tier,
            "predicted_months": round(pred_months, 1),
            "confidence": float(confidence),
            "class_scores": scores,
            "mean_top_k_similarity": float(np.mean([r["similarity"] for r in refs])),
            "references": refs,
        }