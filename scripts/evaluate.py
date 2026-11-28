"""Avaliação offline do modelo (hold-out por usuário).

Para cada usuário amostrado, 20% das avaliações são escondidas. O modelo treina
com o restante e tenta recuperar, no top-K, os filmes que o usuário avaliou bem
(nota >= limiar) entre os escondidos. Métricas: Precision@K, Recall@K, HitRate@K.

Uso: python scripts/evaluate.py --data-dir data --users 200 --k 10
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.data_loader import dataset_path  # noqa: E402
from app.recommender import STRATEGIES, HybridRecommender  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--users", type=int, default=200, help="usuários avaliados")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-ratings", type=int, default=20, help="mínimo de avaliações do usuário")
    ap.add_argument("--threshold", type=float, default=4.0, help="nota mínima para 'relevante'")
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base = dataset_path(Path(args.data_dir))
    with open(base / "movies.csv", newline="", encoding="utf-8") as f:
        items = [(int(r["movieId"]), r["title"], r["genres"]) for r in csv.DictReader(f)]
    by_user: dict[int, list[tuple[int, float]]] = defaultdict(list)
    with open(base / "ratings.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_user[int(r["userId"])].append((int(r["movieId"]), float(r["rating"])))

    rng = random.Random(args.seed)
    eligible = sorted(u for u, rs in by_user.items() if len(rs) >= args.min_ratings)
    sample = rng.sample(eligible, min(args.users, len(eligible)))

    train, test = [], defaultdict(dict)
    sampled = set(sample)
    for uid, rs in by_user.items():
        rs = rs[:]
        if uid in sampled:
            rng.shuffle(rs)
            cut = max(1, int(len(rs) * 0.2))
            test[uid] = dict(rs[:cut])
            rs = rs[cut:]
        train.extend((uid, i, r) for i, r in rs)

    if not sample:
        sys.exit("Nenhum usuário elegível: reduza --min-ratings ou verifique o dataset.")

    model = HybridRecommender(alpha=args.alpha).fit(items, train)
    print(f"treino: {len(train)} avaliações | usuários avaliados: {len(sample)} | K={args.k}\n")
    print(f"{'estratégia':<10} {'P@K':>8} {'R@K':>8} {'HitRate':>8}")
    for strategy in STRATEGIES:
        p = r = h = n = 0.0
        for uid in sample:
            relevant = {i for i, rating in test[uid].items() if rating >= args.threshold}
            if not relevant:
                continue
            recs = {x["item_id"] for x in model.recommend(uid, args.k, strategy)}
            hits = len(recs & relevant)
            p += hits / args.k
            r += hits / len(relevant)
            h += 1 if hits else 0
            n += 1
        print(f"{strategy:<10} {p / n:8.4f} {r / n:8.4f} {h / n:8.4f}")


if __name__ == "__main__":
    main()
