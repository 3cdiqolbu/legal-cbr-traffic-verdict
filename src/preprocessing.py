import logging
import re
from pathlib import Path
import pdfplumber

INDONESIAN_LEGAL_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "pada", "dalam", "untuk", "dengan", "atau",
    "ini", "itu", "adalah", "sebagai", "oleh", "telah", "akan", "dapat", "tidak",
    "ada", "juga", "tersebut", "bahwa", "karena", "atas", "secara", "maka", "namun",
    "tetapi", "sehingga", "antara", "serta", "setelah", "sebelum", "saat", "ketika",
    "menimbang", "mengingat", "memperhatikan", "pengadilan", "negeri", "putusan",
    "perkara", "nomor", "terdakwa", "saksi", "penuntut", "umum", "jaksa", "hakim",
    "majelis", "ketua", "anggota", "panitera", "pengganti", "republik", "indonesia",
    "undang", "pasal", "ayat", "huruf", "angka", "tahun", "bulan", "tanggal", "hari",
    "sidang", "persidangan", "dakwaan", "tuntutan", "keterangan", "barang", "bukti",
    "menyatakan", "menjatuhkan", "menetapkan", "memerintahkan", "membebankan",
}


def setup_logger(log_file: str = "logs/cleaning.log") -> logging.Logger:
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("cbr_preprocessing")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _is_body_object(obj: dict) -> bool:
    """Menyaring karakter watermark vertikal/diagonal & teks abu-abu pudar khas PDF MA RI."""
    if obj.get("object_type") != "char":
        return True

    # 1. Buang karakter vertikal/miring (watermark margin/diagonal)
    if not obj.get("upright", True):
        return False

    # 2. Buang karakter berukuran sangat besar (watermark latar)
    if obj.get("size", 12) > 22:
        return False

    # 3. Buang karakter abu-abu sangat terang (watermark pudar)
    color = obj.get("non_stroking_color")
    if isinstance(color, (int, float)) and color > 0.65:
        return False
    if isinstance(color, (list, tuple)):
        if len(color) == 1 and color[0] > 0.65:
            return False
        if len(color) == 3 and all(c > 0.65 for c in color):
            return False

    return True


def extract_pdf_to_text(pdf_path: Path) -> str:
    """Mengekstrak teks isi putusan sambil membuang layer watermark PDF MA RI."""
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            clean_page = page.filter(_is_body_object)
            text = clean_page.extract_text()
            if text:
                pages_text.append(text)
    return "\n".join(pages_text)


def clean_court_text(text: str) -> str:
    """Membersihkan header, footer, watermark, nomor halaman, dan spasi berlebih."""
    text = re.sub(r"Hal\.\s*\d+\s*dari\s*\d+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"Halaman\s*\d+\s*dari\s*\d+.*", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"Direktori Putusan Mahkamah Agung.*?\.go\.id", " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"Disclaimer.*?(?:mahkamahagung\.go\.id|perubahan.*)",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"(Watermark|WATERMARK).*?(\n|$)", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[-=_]{4,}", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def normalize_for_tfidf(text: str) -> str:
    """Normalisasi khusus TF-IDF: lowercase, hapus non-alfabet, dan saring stopword hukum ID."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [w for w in text.split() if len(w) > 2 and w not in INDONESIAN_LEGAL_STOPWORDS]
    return " ".join(tokens)


def process_raw_documents(
    raw_dir: str = "data/raw",
    plain_dir: str = "data/processed/plain_text",
    clean_dir: str = "data/processed/clean_text",
) -> int:
    """Tahap 1: Konversi PDF/TXT dari data/raw menjadi teks bersih."""
    logger = setup_logger()
    raw_path = Path(raw_dir)
    plain_path = Path(plain_dir)
    clean_path = Path(clean_dir)

    plain_path.mkdir(parents=True, exist_ok=True)
    clean_path.mkdir(parents=True, exist_ok=True)

    all_files = sorted(raw_path.glob("*.pdf")) + sorted(raw_path.glob("*.txt"))

    if not all_files:
        raise FileNotFoundError(
            f"Tidak ditemukan file .pdf atau .txt di '{raw_path.resolve()}'. "
            "Pastikan dokumen putusan sudah berada di folder data/raw/."
        )

    print(f"[Tahap 1] Memproses {len(all_files)} dokumen dari '{raw_dir}'...")
    success = 0

    for file_path in all_files:
        try:
            if file_path.suffix.lower() == ".pdf":
                raw_text = extract_pdf_to_text(file_path)
            else:
                raw_text = file_path.read_text(encoding="utf-8", errors="ignore")

            (plain_path / f"{file_path.stem}.txt").write_text(raw_text, encoding="utf-8")
            cleaned = clean_court_text(raw_text)
            (clean_path / f"{file_path.stem}.txt").write_text(cleaned, encoding="utf-8")

            success += 1
            logger.info(f"OK: {file_path.name} ({len(cleaned)} karakter)")
        except Exception as exc:
            print(f"  [ERROR] Gagal memproses {file_path.name}: {exc}")
            logger.error(f"GAGAL: {file_path.name} -> {exc}")

    print(f"[Tahap 1] Selesai: {success}/{len(all_files)} dokumen bersih tersimpan di '{clean_dir}'.")
    return success


if __name__ == "__main__":
    process_raw_documents()