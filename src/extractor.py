import json
import re
from pathlib import Path
import pandas as pd

ACCIDENT_KEYWORDS = [
    "mengemudikan", "menabrak", "tabrakan", "kecelakaan", "kecepatan",
    "mengantuk", "mabuk", "rem", "oleng", "jalan", "luka", "meninggal",
    "korban", "sepeda motor", "mobil", "truk", "kelalaian", "kurang hati-hati",
]

NON_TRAFFIC_CRIMES = [
    "pencurian", "narkotika", "psikotropika", "penggelapan",
    "penipuan", "pemerasan", "pembunuhan", "penganiayaan", "korupsi",
]


def extract_amar(text: str) -> str:
    """Mengambil blok amar putusan setelah kemunculan 'MENGADILI' terakhir."""
    matches = list(re.finditer(r"M\s*E\s*N\s*G\s*A\s*D\s*I\s*L\s*I", text, flags=re.IGNORECASE))
    if not matches:
        return re.sub(r"\s+", " ", text[-2500:]).strip()

    start = matches[-1].end()
    tail = text[start:]
    end_match = re.search(r"Demikian(?:lah)?\s+diputuskan", tail, flags=re.IGNORECASE)
    amar = tail[: end_match.start()] if end_match else tail[:2500]
    return re.sub(r"\s+", " ", amar).strip()


def parse_duration_months(durasi_text: str) -> float | None:
    """Mengonversi string durasi ('1 (satu) tahun dan 6 (enam) bulan') menjadi total bulan."""
    if not durasi_text or durasi_text in {"-", "Tidak disebutkan"}:
        return None
    text = durasi_text.lower()
    total = 0.0
    tahun = re.search(r"(\d+)\s*(?:\([^)]+\))?\s*tahun", text)
    bulan = re.search(r"(\d+)\s*(?:\([^)]+\))?\s*bulan", text)
    hari = re.search(r"(\d+)\s*(?:\([^)]+\))?\s*hari", text)
    if tahun:
        total += int(tahun.group(1)) * 12
    if bulan:
        total += int(bulan.group(1))
    if hari:
        total += round(int(hari.group(1)) / 30.0, 2)
    return total if total > 0 else None


def classify_verdict(amar_text: str) -> tuple[str, str, float | None]:
    """Menentukan kategori vonis, teks durasi, dan total bulan pidana penjara."""
    amar_lower = amar_text.lower()

    prison_pattern = (
        r"pidana\s+penjara\s+(?:masing-masing\s+)?selama\s*:?\s*"
        r"(\d+\s*(?:\([^)]+\))?\s*(?:tahun|bulan|hari)"
        r"(?:\s*(?:dan|,)?\s*\d+\s*(?:\([^)]+\))?\s*(?:bulan|hari))?)"
    )
    prison_match = re.search(prison_pattern, amar_lower)
    if prison_match or re.search(r"pidana\s+penjara", amar_lower):
        durasi = prison_match.group(1).strip() if prison_match else "Tidak disebutkan"
        return "Penjara", durasi, parse_duration_months(durasi)

    if re.search(r"pidana\s+denda|pidana\s+kurungan", amar_lower):
        return "Denda", "-", None

    if re.search(
        r"membebaskan\s+terdakwa.*dari\s+segala\s+dakwaan|"
        r"melepaskan\s+terdakwa.*dari\s+segala\s+tuntutan",
        amar_lower,
    ):
        return "Bebas", "-", None

    return "Lainnya", "-", None


def categorize_sentence(months: float | None) -> str:
    """Membagi durasi penjara menjadi 3 tier tingkat hukuman yang seimbang."""
    if months is None:
        return "Lainnya"
    if months <= 6:
        return "Ringan (<= 6 bln)"
    if months <= 18:
        return "Sedang (7-18 bln)"
    return "Berat (> 18 bln)"


def validate_traffic_domain(case_id: str, amar_text: str, pasal: str, durasi_bulan: float | None) -> tuple[bool, str]:
    """Menyaring dokumen out-of-domain (Praperadilan atau tindak pidana non-lalu lintas)."""
    if "pid.pra" in case_id.lower():
        return False, "Praperadilan (bukan putusan pidana pokok)"

    amar_head = amar_text[:600].lower()
    has_traffic_signal = any(
        kw in amar_head for kw in ["kecelakaan", "lalu lintas", "kelalaian", "kealpaan", "mengemudikan", "mengendarai"]
    )
    for crime in NON_TRAFFIC_CRIMES:
        if crime in amar_head and not has_traffic_signal:
            return False, f"Tindak pidana non-LLAJ ({crime})"

    if not has_traffic_signal and "310" not in pasal:
        return False, "Tidak ditemukan unsur Pasal 310 / kecelakaan lalu lintas"

    if durasi_bulan is None:
        return False, "Tidak memiliki durasi pidana penjara"

    return True, "Valid"


def extract_fact_summary(text: str, max_sentences: int = 8) -> str:
    """Mengekstrak kalimat kronologi kecelakaan dengan kepadatan kata kunci LLAJ tertinggi."""
    clean_flat = re.sub(r"\s+", " ", text)
    sentences = re.split(r"(?<=[.;])\s+", clean_flat)

    scored = []
    for s in sentences:
        if len(s) < 40 or len(s) > 650:
            continue
        s_lower = s.lower()
        hits = sum(1 for kw in ACCIDENT_KEYWORDS if kw in s_lower)
        if hits >= 2:
            scored.append((hits, s.strip()))

    if scored:
        scored.sort(key=lambda x: x[0], reverse=True)
        return " ".join(s for _, s in scored[:max_sentences])

    fallback = re.search(r"(?:pada\s+hari|bahwa\s+terdakwa)", clean_flat, flags=re.IGNORECASE)
    start = fallback.start() if fallback else 0
    return clean_flat[start : start + 1200].strip()


def extract_case_metadata(text: str, case_id: str, anonymize: bool = True) -> dict:
    """Mengubah satu teks putusan bersih menjadi kamus metadata terstruktur."""
    nomor_match = re.search(r"Nomor\s*:?\s*(\d+/[A-Za-z.\-]+/\d{4}/[A-Za-z.\s]+)", text)
    nomor_perkara = nomor_match.group(1).strip() if nomor_match else ""

    tgl_match = re.search(
        r"diputuskan.*?tanggal\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not tgl_match:
        tgl_match = re.search(r"tanggal\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})", text, flags=re.IGNORECASE)
    tanggal = tgl_match.group(1).strip() if tgl_match else ""

    pasal_matches = re.findall(r"Pasal\s+(\d+(?:\s*ayat\s*\(\d+\))?)", text, flags=re.IGNORECASE)
    pasal = ", ".join(sorted(set(f"Pasal {p.strip()}" for p in pasal_matches)))

    amar = extract_amar(text)
    vonis, durasi_penjara, durasi_bulan = classify_verdict(amar)
    kategori_hukuman = categorize_sentence(durasi_bulan)
    is_valid, filter_reason = validate_traffic_domain(case_id, amar, pasal, durasi_bulan)
    ringkasan_fakta = extract_fact_summary(text)
    feature_text = f"{pasal}. {ringkasan_fakta}".strip()

    record = {
        "case_id": case_id,
        "nomor_perkara": nomor_perkara,
        "tanggal": tanggal,
        "pasal": pasal,
        "ringkasan_fakta": ringkasan_fakta,
        "feature_text": feature_text,
        "amar_putusan": amar,
        "vonis": vonis,
        "durasi_penjara": durasi_penjara,
        "durasi_bulan": durasi_bulan,
        "kategori_hukuman": kategori_hukuman,
        "is_valid_lalin": is_valid,
        "alasan_filter": filter_reason,
    }
    if not anonymize:
        tdk = re.search(r"Nama\s+lengkap\s*:\s*([A-Za-z\s'.]+)", text)
        record["terdakwa"] = tdk.group(1).strip() if tdk else ""
    return record


def build_dataset(
    clean_dir: str = "data/processed/clean_text",
    out_dir: str = "data/processed",
) -> pd.DataFrame:
    """Tahap 2: Membangun dataset audit (semua dokumen) & dataset bersih cases_v2.csv."""
    clean_path = Path(clean_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(clean_path.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(
            f"Folder '{clean_dir}' masih kosong. Jalankan 'python -m src.preprocessing' terlebih dahulu."
        )

    all_rows = [
        extract_case_metadata(f.read_text(encoding="utf-8", errors="ignore"), f.stem, anonymize=True)
        for f in txt_files
    ]
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(out_path / "cases_audit.csv", index=False, encoding="utf-8")

    excluded = df_all[~df_all["is_valid_lalin"]]
    df_valid = df_all[df_all["is_valid_lalin"]].reset_index(drop=True)

    csv_path = out_path / "cases_v2.csv"
    json_path = out_path / "cases_v2.json"
    df_valid.to_csv(csv_path, index=False, encoding="utf-8")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(df_valid.to_dict(orient="records"), f, indent=2, ensure_ascii=False)

    print(f"[Tahap 2] Total diproses: {len(df_all)} | Valid LLAJ: {len(df_valid)} | Disaring: {len(excluded)}")
    if not excluded.empty:
        print("\nDokumen Disaring (Out-of-Domain):")
        for _, r in excluded.iterrows():
            print(f"  - {r['case_id']} -> {r['alasan_filter']}")

    print("\nDistribusi Kategori Hukuman (v2):")
    print(df_valid["kategori_hukuman"].value_counts().to_string())
    return df_valid


if __name__ == "__main__":
    build_dataset()