"""Configuração da aplicação (lida de variáveis de ambiente)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    db_path: Path | None = None  # padrão: <data_dir>/app.db
    auto_download: bool = True  # baixa o MovieLens na primeira execução
    movielens_url: str = MOVIELENS_URL
    alpha: float = 0.7  # peso do filtro colaborativo no híbrido (1-alpha = conteúdo)
    popularity_weight: float = 0.1  # peso do prior de popularidade no score final

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path or (self.data_dir / "app.db")

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(os.getenv("DATA_DIR", "data"))
        db_path = os.getenv("DB_PATH")
        return cls(
            data_dir=data_dir,
            db_path=Path(db_path) if db_path else None,
            auto_download=_env_bool("AUTO_DOWNLOAD", True),
            movielens_url=os.getenv("MOVIELENS_URL", MOVIELENS_URL),
            alpha=float(os.getenv("HYBRID_ALPHA", "0.7")),
            popularity_weight=float(os.getenv("POPULARITY_WEIGHT", "0.1")),
        )
