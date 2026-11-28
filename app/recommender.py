"""Modelo de recomendação híbrido.

Três sinais são combinados:

1. Filtragem colaborativa item-item (cosseno ajustado): itens são parecidos se
   os mesmos usuários os avaliaram de forma parecida (notas centradas na média
   de cada usuário).
2. Filtragem baseada em conteúdo: perfil de gêneros do usuário (TF-IDF dos
   gêneros ponderado pelas notas) + gêneros favoritos declarados.
3. Prior de popularidade: média bayesiana das notas (evita filme com uma única
   nota 5 dominar o ranking). Também resolve o cold start.

Esta classe é independente de FastAPI/SQLite: recebe listas e devolve dicts.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .db import split_genres

STRATEGIES = ("hybrid", "cf", "content", "popular")
PREF_WEIGHT = 0.3  # peso de cada gênero favorito declarado no perfil de conteúdo


def _tokenize(genres: str) -> list[str]:
    return split_genres(genres)


class HybridRecommender:
    def __init__(
        self,
        alpha: float = 0.7,
        popularity_weight: float = 0.1,
        shrink: float = 5.0,
        bayes_m: float = 10.0,
        max_profile: int = 300,
    ):
        self.alpha = alpha
        self.popularity_weight = popularity_weight
        self.shrink = shrink  # regularização: poucas evidências => score mais perto de 0
        self.bayes_m = bayes_m
        self.max_profile = max_profile  # limita itens usados do perfil (memória)
        self._fitted = False

    # ------------------------------------------------------------------ treino
    def fit(
        self,
        items: Iterable[tuple[int, str, str]],
        ratings: Iterable[tuple[int, int, float]],
    ) -> "HybridRecommender":
        items = list(items)
        self.item_ids = np.array([i[0] for i in items], dtype=np.int64)
        self.item_index = {int(iid): k for k, iid in enumerate(self.item_ids)}
        self.titles = {i[0]: i[1] for i in items}
        self.genres = {i[0]: split_genres(i[2]) for i in items}
        n_items = len(items)

        # --- conteúdo: TF-IDF de gêneros
        self.vectorizer: TfidfVectorizer | None = TfidfVectorizer(
            tokenizer=_tokenize, lowercase=False, token_pattern=None
        )
        try:
            self.tfidf = self.vectorizer.fit_transform([i[2] for i in items]).tocsr()
            self.genre_vocab = {g.lower(): k for g, k in self.vectorizer.vocabulary_.items()}
            self.genre_binary = (self.tfidf > 0).astype(np.float64).tocsr()
        except ValueError:  # nenhum gênero no catálogo
            self.vectorizer = None
            self.tfidf = sparse.csr_matrix((n_items, 0))
            self.genre_vocab = {}
            self.genre_binary = self.tfidf

        # --- interações
        self.user_ratings: dict[int, dict[int, float]] = {}
        rows, cols, vals = [], [], []
        user_index: dict[int, int] = {}
        for uid, iid, r in ratings:
            if iid not in self.item_index:
                continue
            self.user_ratings.setdefault(uid, {})[iid] = float(r)
        for uid, rated in self.user_ratings.items():
            u = user_index.setdefault(uid, len(user_index))
            mean = float(np.mean(list(rated.values())))
            for iid, r in rated.items():
                rows.append(u)
                cols.append(self.item_index[iid])
                vals.append(r - mean)  # centra na média do usuário
        n_users = len(user_index)
        self.item_user = sparse.csr_matrix(
            (vals, (cols, rows)), shape=(n_items, max(n_users, 1)), dtype=np.float64
        )
        self.item_user.eliminate_zeros()

        # --- popularidade (média bayesiana)
        raw = [r for rated in self.user_ratings.values() for r in rated.values()]
        self.global_mean = float(np.mean(raw)) if raw else 3.0
        counts = np.zeros(n_items)
        sums = np.zeros(n_items)
        for rated in self.user_ratings.values():
            for iid, r in rated.items():
                k = self.item_index[iid]
                counts[k] += 1
                sums[k] += r
        self.item_counts = counts
        self.pop_score = (sums + self.bayes_m * self.global_mean) / (counts + self.bayes_m)
        self._fitted = True
        return self

    # --------------------------------------------------------------- utilidades
    @staticmethod
    def _norm(vec: np.ndarray, cand: np.ndarray) -> np.ndarray:
        """Min-max usando só os candidatos (itens ainda não vistos)."""
        if not cand.any():
            return np.zeros_like(vec)
        lo, hi = vec[cand].min(), vec[cand].max()
        if hi - lo < 1e-12:
            return np.zeros_like(vec)
        return (vec - lo) / (hi - lo)

    def _profile(self, rated: dict[int, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(índices, notas, notas centradas) dos itens do usuário que estão no catálogo."""
        pairs = [(self.item_index[i], r) for i, r in rated.items() if i in self.item_index]
        if not pairs:
            return None
        idx = np.array([p[0] for p in pairs])
        r = np.array([p[1] for p in pairs])
        c = r - r.mean()
        if np.allclose(c, 0):  # usuário só dá a mesma nota: usa a média global
            c = r - self.global_mean
        if len(idx) > self.max_profile:  # mantém os itens mais "opinativos"
            keep = np.argsort(-np.abs(c), kind="stable")[: self.max_profile]
            idx, r, c = idx[keep], r[keep], c[keep]
        return idx, r, c

    def _cf(self, rated: dict[int, float]):
        prof = self._profile(rated)
        if prof is None or self.item_user.nnz == 0:
            return None
        idx, r, c = prof
        sims = cosine_similarity(self.item_user[idx], self.item_user, dense_output=True)
        sims = np.clip(sims, 0, None)
        sims[np.arange(len(idx)), idx] = 0.0
        scores = (c @ sims) / (sims.sum(axis=0) + self.shrink)
        return scores, (idx, r, c, sims)

    def _pref_vector(self, preferred: Sequence[str]) -> np.ndarray:
        vec = np.zeros(len(self.genre_vocab))
        for g in preferred:
            k = self.genre_vocab.get(g.lower())
            if k is not None:
                vec[k] = 1.0
        return vec

    def _content(self, rated: dict[int, float], preferred: Sequence[str]) -> np.ndarray | None:
        if self.vectorizer is None:
            return None
        profile = np.zeros(self.tfidf.shape[1])
        prof = self._profile(rated)
        if prof is not None:
            idx, _, c = prof
            denom = max(float(np.abs(c).sum()), 1e-9)
            profile += np.asarray(self.tfidf[idx].T @ c).ravel() / denom
        profile += PREF_WEIGHT * self._pref_vector(preferred)
        norm = np.linalg.norm(profile)
        if norm < 1e-12:
            return None
        return np.asarray(self.tfidf @ profile).ravel() / norm

    def _row(self, k: int, score: float, reason: str) -> dict:
        iid = int(self.item_ids[k])
        return {
            "item_id": iid,
            "title": self.titles[iid],
            "genres": self.genres[iid],
            "score": round(float(score), 4),
            "reason": reason,
        }

    # -------------------------------------------------------------- recomendar
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        strategy: str = "hybrid",
        preferred_genres: Sequence[str] = (),
    ) -> list[dict]:
        if strategy not in STRATEGIES:
            raise ValueError(f"Estratégia inválida: {strategy}. Use uma de {STRATEGIES}.")
        if not self._fitted:
            raise RuntimeError("Modelo não treinado.")
        rated = self.user_ratings.get(user_id, {})
        n_items = len(self.item_ids)

        cand = np.ones(n_items, dtype=bool)
        for iid in rated:
            if iid in self.item_index:
                cand[self.item_index[iid]] = False
        if not cand.any():
            return []

        pop = self._norm(self.pop_score, cand)
        cf = content = None
        cf_ctx = None
        if strategy in ("hybrid", "cf") and rated:
            res = self._cf(rated)
            if res is not None:
                cf, cf_ctx = res
        if strategy in ("hybrid", "content"):
            content = self._content(rated, preferred_genres)

        pref_set = {g.lower() for g in preferred_genres}
        if cf is None and content is None:
            # Cold start / estratégia "popular": popularidade + gêneros favoritos.
            final = pop
            if pref_set and self.vectorizer is not None:
                pv = self._pref_vector(preferred_genres)
                match = (self.genre_binary @ pv) / max(len(pref_set), 1)
                final = 0.7 * pop + 0.3 * np.asarray(match).ravel()
        else:
            parts = []
            if cf is not None:
                parts.append((self.alpha, self._norm(cf, cand)))
            if content is not None:
                parts.append((1 - self.alpha, self._norm(content, cand)))
            total = sum(w for w, _ in parts)
            combined = sum(w * s for w, s in parts) / total
            final = (1 - self.popularity_weight) * combined + self.popularity_weight * pop

        masked = np.where(cand, final, -np.inf)
        order = np.argsort(-masked, kind="stable")[:n]
        results = []
        for k in order:
            if not np.isfinite(masked[k]):
                break
            results.append(self._row(int(k), masked[k], self._reason(int(k), cf_ctx, pref_set)))
        return results

    def _reason(self, k: int, cf_ctx, pref_set: set[str]) -> str:
        if cf_ctx is not None:
            idx, r, c, sims = cf_ctx
            contrib = c * sims[:, k]
            best = int(np.argmax(contrib))
            if contrib[best] > 0:
                iid = int(self.item_ids[idx[best]])
                return f"Parecido com '{self.titles[iid]}', que você avaliou com nota {r[best]:g}"
        shared = [g for g in self.genres[int(self.item_ids[k])] if g.lower() in pref_set]
        if shared:
            return "Combina com seus gêneros favoritos: " + ", ".join(shared)
        return "Bem avaliado pela comunidade"

    # ----------------------------------------------------------------- similares
    def similar_items(self, item_id: int, n: int = 10) -> list[dict]:
        if item_id not in self.item_index:
            raise KeyError(item_id)
        k0 = self.item_index[item_id]
        cf_sim = np.zeros(len(self.item_ids))
        if self.item_user.nnz and self.item_user[k0].nnz:
            cf_sim = np.clip(cosine_similarity(self.item_user[k0], self.item_user)[0], 0, None)
        content_sim = np.zeros(len(self.item_ids))
        if self.vectorizer is not None:
            content_sim = np.asarray((self.tfidf[k0] @ self.tfidf.T).todense()).ravel()
        score = 0.7 * cf_sim + 0.3 * content_sim
        score[k0] = -np.inf
        order = np.argsort(-score, kind="stable")[:n]
        return [
            self._row(int(k), score[k], "Item parecido (usuários e gêneros em comum)")
            for k in order
            if np.isfinite(score[k]) and score[k] > 0
        ]
