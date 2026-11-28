"""Dataset sintético com dois grupos de gosto bem definidos (para testes determinísticos).

- Itens 1-6: Action; itens 7-12: Romance; itens 13-14: Comedy (ninguém avalia).
- Usuários 1-10 amam Action (nota 5) e odeiam Romance (nota 1).
- Usuários 11-20 fazem o contrário.
Cada usuário deixa de avaliar alguns itens, que viram candidatos a recomendação.
"""
from __future__ import annotations

import csv
from pathlib import Path

ACTION = list(range(1, 7))
ROMANCE = list(range(7, 13))
COMEDY = [13, 14]


def synthetic_items() -> list[tuple[int, str, str]]:
    items = [(i, f"Action Movie {i}", "Action") for i in ACTION]
    items += [(i, f"Romance Movie {i}", "Romance") for i in ROMANCE]
    items += [(i, f"Comedy Movie {i}", "Comedy") for i in COMEDY]
    return items


def synthetic_ratings() -> list[tuple[int, int, float]]:
    ratings = []
    for u in range(1, 21):
        action_fan = u <= 10
        hidden_action = ACTION[u % 6]  # um filme de ação que o usuário não avaliou
        hidden_romance = ROMANCE[u % 6]
        for i in ACTION:
            if i != hidden_action:
                ratings.append((u, i, 5.0 if action_fan else 1.0))
        for i in ROMANCE:
            if i != hidden_romance:
                ratings.append((u, i, 1.0 if action_fan else 5.0))
    return ratings


def write_movielens_csv(directory: Path) -> Path:
    """Escreve movies.csv/ratings.csv no formato do MovieLens em <directory>/ml-latest-small."""
    target = directory / "ml-latest-small"
    target.mkdir(parents=True, exist_ok=True)
    with open(target / "movies.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "title", "genres"])
        w.writerows(synthetic_items())
    with open(target / "ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        for u, i, r in synthetic_ratings():
            w.writerow([u, i, r, 0])
    return target
