"""Serviço que mantém o modelo sincronizado com o banco (retreino sob demanda)."""
from __future__ import annotations

import threading

from .config import Settings
from .db import Database
from .recommender import HybridRecommender


class RecommenderService:
    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.settings = settings
        self._model: HybridRecommender | None = None
        self._fit_version = -1
        self._lock = threading.Lock()

    def model(self) -> HybridRecommender:
        """Retorna o modelo, retreinando se o banco mudou desde o último treino."""
        with self._lock:
            if self._model is None or self._fit_version != self.db.version:
                version = self.db.version  # lido antes: escrita concorrente => novo retreino depois
                model = HybridRecommender(
                    alpha=self.settings.alpha,
                    popularity_weight=self.settings.popularity_weight,
                )
                model.fit(self.db.all_items(), self.db.all_ratings())
                self._model, self._fit_version = model, version
            return self._model
