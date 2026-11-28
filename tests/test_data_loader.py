"""Testes da importação do dataset (formato MovieLens)."""
from app.data_loader import ensure_dataset, has_dataset, seed_database
from app.db import Database
from tests.helpers import write_movielens_csv


def test_seed_database_from_movielens_csv(tmp_path):
    write_movielens_csv(tmp_path)
    db = Database(tmp_path / "app.db")
    stats = seed_database(db, tmp_path / "ml-latest-small")
    assert stats == {"users": 20, "items": 14, "ratings": 200}
    assert db.get_item(1)["title"] == "Action Movie 1"


def test_ensure_dataset_without_download_returns_none(tmp_path):
    assert not has_dataset(tmp_path)
    assert ensure_dataset(tmp_path, "http://invalid.local/x.zip", download=False) is None


def test_ensure_dataset_uses_existing_files(tmp_path):
    write_movielens_csv(tmp_path)
    assert ensure_dataset(tmp_path, "http://invalid.local/x.zip", download=False) == tmp_path / "ml-latest-small"


def test_ensure_dataset_survives_network_failure(tmp_path):
    assert ensure_dataset(tmp_path, "http://invalid.invalid/x.zip", download=True) is None
