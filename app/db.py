"""Camada de persistência (SQLite, biblioteca padrão)."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

NO_GENRES = "(no genres listed)"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    preferred_genres TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    genres TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS ratings (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    rating REAL NOT NULL,
    PRIMARY KEY (user_id, item_id)
);
CREATE INDEX IF NOT EXISTS idx_ratings_item ON ratings(item_id);
"""


def split_genres(value: str | None) -> list[str]:
    """'Action|Comedy' -> ['Action', 'Comedy'] (ignora vazio e '(no genres listed)')."""
    if not value:
        return []
    return [g for g in value.split("|") if g and g != NO_GENRES]


def join_genres(genres: Iterable[str]) -> str:
    return "|".join(genres)


class Database:
    """Acesso ao SQLite. Uma conexão por operação (seguro com threads do FastAPI).

    `version` é incrementada a cada escrita que afeta o modelo; o serviço de
    recomendação usa isso para saber quando precisa retreinar.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.version = 0
        self._vlock = threading.Lock()
        with self.session() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _bump(self) -> None:
        with self._vlock:
            self.version += 1

    # ------------------------------------------------------------------ users
    def create_user(self, name: str | None, preferred_genres: list[str]) -> dict:
        with self.session() as conn:
            cur = conn.execute(
                "INSERT INTO users (name, preferred_genres) VALUES (?, ?)",
                (name, join_genres(preferred_genres)),
            )
            user_id = cur.lastrowid
        self._bump()
        return self.get_user(user_id)  # type: ignore[return-value]

    def get_user(self, user_id: int) -> dict | None:
        with self.session() as conn:
            row = conn.execute(
                """SELECT u.id, u.name, u.preferred_genres,
                          (SELECT COUNT(*) FROM ratings r WHERE r.user_id = u.id) AS n_ratings
                   FROM users u WHERE u.id = ?""",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "preferred_genres": split_genres(row["preferred_genres"]),
            "n_ratings": row["n_ratings"],
        }

    def set_preferences(self, user_id: int, genres: list[str]) -> bool:
        with self.session() as conn:
            cur = conn.execute(
                "UPDATE users SET preferred_genres = ? WHERE id = ?",
                (join_genres(genres), user_id),
            )
            return cur.rowcount > 0  # preferências são lidas na hora da recomendação

    # ------------------------------------------------------------------ items
    def create_item(self, title: str, genres: list[str]) -> dict:
        with self.session() as conn:
            cur = conn.execute(
                "INSERT INTO items (title, genres) VALUES (?, ?)",
                (title, join_genres(genres)),
            )
            item_id = cur.lastrowid
        self._bump()
        return self.get_item(item_id)  # type: ignore[return-value]

    _ITEM_SELECT = """
        SELECT i.id, i.title, i.genres,
               AVG(r.rating) AS avg_rating, COUNT(r.rating) AS n_ratings
        FROM items i LEFT JOIN ratings r ON r.item_id = i.id
    """

    @staticmethod
    def _item_row(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "title": row["title"],
            "genres": split_genres(row["genres"]),
            "avg_rating": round(row["avg_rating"], 3) if row["avg_rating"] is not None else None,
            "n_ratings": row["n_ratings"],
        }

    def get_item(self, item_id: int) -> dict | None:
        with self.session() as conn:
            row = conn.execute(
                self._ITEM_SELECT + " WHERE i.id = ? GROUP BY i.id", (item_id,)
            ).fetchone()
        return self._item_row(row) if row and row["id"] is not None else None

    def list_items(
        self, search: str | None = None, genre: str | None = None, limit: int = 20, offset: int = 0
    ) -> list[dict]:
        where, params = [], []
        if search:
            where.append("i.title LIKE ?")
            params.append(f"%{search}%")
        if genre:
            where.append("('|' || i.genres || '|') LIKE ?")
            params.append(f"%|{genre}|%")
        sql = self._ITEM_SELECT
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " GROUP BY i.id ORDER BY i.id LIMIT ? OFFSET ?"
        with self.session() as conn:
            rows = conn.execute(sql, (*params, limit, offset)).fetchall()
        return [self._item_row(r) for r in rows]

    def known_genres(self) -> list[str]:
        with self.session() as conn:
            rows = conn.execute("SELECT DISTINCT genres FROM items").fetchall()
        found: set[str] = set()
        for r in rows:
            found.update(split_genres(r["genres"]))
        return sorted(found)

    # ---------------------------------------------------------------- ratings
    def upsert_rating(self, user_id: int, item_id: int, rating: float) -> None:
        with self.session() as conn:
            conn.execute(
                """INSERT INTO ratings (user_id, item_id, rating) VALUES (?, ?, ?)
                   ON CONFLICT(user_id, item_id) DO UPDATE SET rating = excluded.rating""",
                (user_id, item_id, rating),
            )
        self._bump()

    def user_ratings(self, user_id: int) -> list[dict]:
        with self.session() as conn:
            rows = conn.execute(
                """SELECT r.item_id, i.title, r.rating FROM ratings r
                   JOIN items i ON i.id = r.item_id
                   WHERE r.user_id = ? ORDER BY r.rating DESC, r.item_id""",
                (user_id,),
            ).fetchall()
        return [{"item_id": r["item_id"], "title": r["title"], "rating": r["rating"]} for r in rows]

    # ------------------------------------------------------- carga para o modelo
    def all_items(self) -> list[tuple[int, str, str]]:
        with self.session() as conn:
            rows = conn.execute("SELECT id, title, genres FROM items ORDER BY id").fetchall()
        return [(r["id"], r["title"], r["genres"]) for r in rows]

    def all_ratings(self) -> list[tuple[int, int, float]]:
        with self.session() as conn:
            rows = conn.execute("SELECT user_id, item_id, rating FROM ratings").fetchall()
        return [(r["user_id"], r["item_id"], r["rating"]) for r in rows]

    def counts(self) -> dict:
        with self.session() as conn:
            return {
                "users": conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
                "items": conn.execute("SELECT COUNT(*) FROM items").fetchone()[0],
                "ratings": conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0],
            }

    def is_empty(self) -> bool:
        return self.counts()["items"] == 0

    def bulk_load(
        self,
        user_ids: Iterable[int],
        items: Iterable[tuple[int, str, str]],
        ratings: Iterable[tuple[int, int, float]],
    ) -> None:
        """Carga inicial em lote (usada para importar o MovieLens)."""
        with self.session() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO users (id, name) VALUES (?, ?)",
                ((u, f"user_{u}") for u in user_ids),
            )
            conn.executemany("INSERT OR IGNORE INTO items (id, title, genres) VALUES (?, ?, ?)", items)
            conn.executemany(
                "INSERT OR REPLACE INTO ratings (user_id, item_id, rating) VALUES (?, ?, ?)",
                ratings,
            )
        self._bump()
