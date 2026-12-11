import argparse
from src.benchmark import run_benchmark
from src.extractor import build_dataset
from src.preprocessing import process_raw_documents


def main():
    parser = argparse.ArgumentParser(description="Jalankan pipeline Legal CBR Traffic Verdict end-to-end.")
    parser.add_argument(
        "--skip-indobert",
        action="store_true",
        help="Lewati benchmark IndoBERT jika ingin uji cepat menggunakan TF-IDF saja.",
    )
    args = parser.parse_args()

    process_raw_documents()
    build_dataset()
    run_benchmark(include_indobert=not args.skip_indobert)


if __name__ == "__main__":
    main()