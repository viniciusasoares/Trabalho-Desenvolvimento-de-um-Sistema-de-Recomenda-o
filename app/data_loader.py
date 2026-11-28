"""Download e importação do dataset MovieLens (ml-latest-small)."""
from __future__ import annotations

import csv
import io
import logging
import urllib.request
import zipfile
from pathlib import Path

from .db import Database

logger = logging.getLogger(__name__)
DATASET_DIRNAME = "ml-latest-small"


def dataset_path(data_dir: Path) -> Path:
    return data_dir / DATASET_DIRNAME


def has_dataset(data_dir: Path) -> bool:
    p = dataset_path(data_dir)
    return (p / "movies.csv").exists() and (p / "ratings.csv").exists()


def ensure_dataset(data_dir: Path, url: str, download: bool = True) -> Path | None:
    """Retorna a pasta com movies.csv/ratings.csv, baixando se necessário."""
    if has_dataset(data_dir):
        return dataset_path(data_dir)
    if not download:
        return None
    try:
        logger.info("Baixando MovieLens de %s ...", url)
        data_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (URL configurável)
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            zf.extractall(data_dir)
    except Exception as exc:  # rede indisponível, etc.
        logger.warning("Não foi possível baixar o dataset: %s", exc)
        return None
    return dataset_path(data_dir) if has_dataset(data_dir) else None


def seed_database(db: Database, dataset_dir: Path) -> dict:
    """Importa movies.csv e ratings.csv para o banco."""
    with open(dataset_dir / "movies.csv", newline="", encoding="utf-8") as f:
        items = [(int(r["movieId"]), r["title"], r["genres"]) for r in csv.DictReader(f)]
    movie_ids = {i[0] for i in items}

    ratings, user_ids = [], set()
    with open(dataset_dir / "ratings.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mid = int(r["movieId"])
            if mid in movie_ids:
                uid = int(r["userId"])
                user_ids.add(uid)
                ratings.append((uid, mid, float(r["rating"])))

    db.bulk_load(sorted(user_ids), items, ratings)
    stats = db.counts()
    logger.info("Banco populado: %s", stats)
    return stats
