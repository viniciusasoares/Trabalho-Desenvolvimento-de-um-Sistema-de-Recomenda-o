"""Testes da camada de persistência."""
import pytest

from app.db import Database, split_genres


@pytest.fixture()
def db(tmp_path):
    return Database(tmp_path / "test.db")


def test_split_genres_ignores_no_genres():
    assert split_genres("Action|Comedy") == ["Action", "Comedy"]
    assert split_genres("(no genres listed)") == []
    assert split_genres("") == []


def test_create_and_get_user(db):
    user = db.create_user("Ana", ["Action"])
    assert user["id"] == 1 and user["preferred_genres"] == ["Action"] and user["n_ratings"] == 0
    assert db.get_user(999) is None


def test_set_preferences(db):
    u = db.create_user(None, [])
    assert db.set_preferences(u["id"], ["Comedy", "Drama"])
    assert db.get_user(u["id"])["preferred_genres"] == ["Comedy", "Drama"]
    assert not db.set_preferences(999, [])


def test_rating_upsert_updates_instead_of_duplicating(db):
    u = db.create_user("A", [])
    i = db.create_item("Filme", ["Drama"])
    db.upsert_rating(u["id"], i["id"], 3.0)
    db.upsert_rating(u["id"], i["id"], 5.0)
    assert db.user_ratings(u["id"]) == [{"item_id": i["id"], "title": "Filme", "rating": 5.0}]
    assert db.get_item(i["id"])["avg_rating"] == 5.0


def test_foreign_keys_enforced(db):
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        db.upsert_rating(1, 1, 4.0)


def test_version_bumps_on_writes(db):
    v0 = db.version
    db.create_item("X", [])
    assert db.version > v0


def test_list_items_filters(db):
    db.create_item("Toy Story", ["Animation", "Comedy"])
    db.create_item("Heat", ["Action"])
    assert [i["title"] for i in db.list_items(search="toy")] == ["Toy Story"]
    assert [i["title"] for i in db.list_items(genre="Action")] == ["Heat"]
    assert db.known_genres() == ["Action", "Animation", "Comedy"]


def test_new_ids_continue_after_bulk_load(db):
    db.bulk_load([100], [(500, "Velho", "Drama")], [(100, 500, 4.0)])
    assert db.create_item("Novo", [])["id"] == 501
    assert db.create_user(None, [])["id"] == 101
