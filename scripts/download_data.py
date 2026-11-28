"""Baixa o MovieLens (ml-latest-small) para a pasta data/.

Uso: python scripts/download_data.py [--data-dir data]
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import MOVIELENS_URL  # noqa: E402
from app.data_loader import ensure_dataset  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--url", default=MOVIELENS_URL)
    args = ap.parse_args()
    path = ensure_dataset(Path(args.data_dir), args.url, download=True)
    if path is None:
        sys.exit("Falha ao obter o dataset (verifique a conexão com a internet).")
    print(f"Dataset pronto em {path}")
