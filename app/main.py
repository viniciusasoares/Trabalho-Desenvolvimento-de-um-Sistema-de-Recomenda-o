"""API de recomendação de filmes (FastAPI)."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request

from .config import Settings
from .data_loader import ensure_dataset, seed_database
from .db import Database
from .schemas import (
    ItemCreate,
    ItemOut,
    PreferencesUpdate,
    RatingIn,
    RatingOut,
    RecommendationOut,
    RecommendationsResponse,
    Strategy,
    UserCreate,
    UserOut,
)
from .service import RecommenderService

logger = logging.getLogger("recommender")

DESCRIPTION = """
Sistema de recomendação de filmes **híbrido** (filtragem colaborativa item-item +
baseada em conteúdo + popularidade bayesiana), treinado com o dataset **MovieLens**.

* Crie usuários e itens, registre avaliações e atualize preferências de gênero.
* Peça recomendações com `GET /users/{id}/recommendations` e escolha a estratégia
  (`hybrid`, `cf`, `content`, `popular`).
"""


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_service(request: Request) -> RecommenderService:
    return request.app.state.service


def canonical_genres(db: Database, genres: list[str], allow_new: bool) -> list[str]:
    """Ajusta a caixa dos gêneros para a do catálogo ('sci-fi' -> 'Sci-Fi').

    Gêneros desconhecidos: erro 422 (preferências) ou aceitos (novos itens).
    """
    known = {g.lower(): g for g in db.known_genres()}
    result, unknown = [], []
    for g in genres:
        if g.lower() in known:
            result.append(known[g.lower()])
        elif allow_new or not known:
            result.append(g)
        else:
            unknown.append(g)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail={"message": "Gêneros desconhecidos", "unknown": unknown, "valid": sorted(known.values())},
        )
    return result


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(settings.resolved_db_path)
        if db.is_empty():
            dataset = ensure_dataset(settings.data_dir, settings.movielens_url, settings.auto_download)
            if dataset:
                seed_database(db, dataset)
            else:
                logger.warning("Dataset MovieLens indisponível: iniciando com catálogo vazio.")
        app.state.db = db
        app.state.service = RecommenderService(db, settings)
        yield

    app = FastAPI(title="Movie Recommender API", description=DESCRIPTION, version="1.0.0", lifespan=lifespan)

    # ------------------------------------------------------------------ saúde
    @app.get("/health", tags=["Sistema"])
    def health(db: Database = Depends(get_db)):
        return {"status": "ok", **db.counts()}

    @app.get("/genres", response_model=list[str], tags=["Itens"])
    def genres(db: Database = Depends(get_db)):
        """Lista os gêneros existentes no catálogo."""
        return db.known_genres()

    # --------------------------------------------------------------- usuários
    @app.post("/users", response_model=UserOut, status_code=201, tags=["Usuários"])
    def create_user(body: UserCreate, db: Database = Depends(get_db)):
        """Cria um usuário (opcionalmente com gêneros favoritos)."""
        prefs = canonical_genres(db, body.preferred_genres, allow_new=False)
        return db.create_user(body.name, prefs)

    @app.get("/users/{user_id}", response_model=UserOut, tags=["Usuários"])
    def get_user(user_id: int, db: Database = Depends(get_db)):
        user = db.get_user(user_id)
        if user is None:
            raise HTTPException(404, "Usuário não encontrado")
        return user

    @app.put("/users/{user_id}/preferences", response_model=UserOut, tags=["Usuários"])
    def update_preferences(user_id: int, body: PreferencesUpdate, db: Database = Depends(get_db)):
        """Substitui os gêneros favoritos do usuário (afeta as próximas recomendações)."""
        if db.get_user(user_id) is None:
            raise HTTPException(404, "Usuário não encontrado")
        prefs = canonical_genres(db, body.preferred_genres, allow_new=False)
        db.set_preferences(user_id, prefs)
        return db.get_user(user_id)

    # ------------------------------------------------------------------ itens
    @app.post("/items", response_model=ItemOut, status_code=201, tags=["Itens"])
    def create_item(body: ItemCreate, db: Database = Depends(get_db)):
        """Adiciona um novo filme ao catálogo."""
        return db.create_item(body.title, canonical_genres(db, body.genres, allow_new=True))

    @app.get("/items", response_model=list[ItemOut], tags=["Itens"])
    def list_items(
        search: str | None = Query(None, description="Trecho do título"),
        genre: str | None = Query(None, description="Filtra por gênero"),
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
        db: Database = Depends(get_db),
    ):
        if genre:
            genre = canonical_genres(db, [genre], allow_new=True)[0]
        return db.list_items(search, genre, limit, offset)

    @app.get("/items/{item_id}", response_model=ItemOut, tags=["Itens"])
    def get_item(item_id: int, db: Database = Depends(get_db)):
        item = db.get_item(item_id)
        if item is None:
            raise HTTPException(404, "Item não encontrado")
        return item

    @app.get("/items/{item_id}/similar", response_model=list[RecommendationOut], tags=["Itens"])
    def similar_items(
        item_id: int,
        n: int = Query(10, ge=1, le=100),
        db: Database = Depends(get_db),
        service: RecommenderService = Depends(get_service),
    ):
        """Filmes parecidos (usuários e gêneros em comum)."""
        if db.get_item(item_id) is None:
            raise HTTPException(404, "Item não encontrado")
        return service.model().similar_items(item_id, n)

    # ------------------------------------------------------------- avaliações
    @app.post("/users/{user_id}/ratings", response_model=RatingOut, status_code=201, tags=["Avaliações"])
    def rate_item(user_id: int, body: RatingIn, db: Database = Depends(get_db)):
        """Registra (ou atualiza) a nota de um usuário para um filme."""
        if db.get_user(user_id) is None:
            raise HTTPException(404, "Usuário não encontrado")
        item = db.get_item(body.item_id)
        if item is None:
            raise HTTPException(404, "Item não encontrado")
        db.upsert_rating(user_id, body.item_id, body.rating)
        return {"item_id": body.item_id, "title": item["title"], "rating": body.rating}

    @app.get("/users/{user_id}/ratings", response_model=list[RatingOut], tags=["Avaliações"])
    def list_ratings(user_id: int, db: Database = Depends(get_db)):
        if db.get_user(user_id) is None:
            raise HTTPException(404, "Usuário não encontrado")
        return db.user_ratings(user_id)

    # ----------------------------------------------------------- recomendações
    @app.get(
        "/users/{user_id}/recommendations",
        response_model=RecommendationsResponse,
        tags=["Recomendações"],
    )
    def recommendations(
        user_id: int,
        n: int = Query(10, ge=1, le=100, description="Quantidade de itens"),
        strategy: Strategy = Query("hybrid", description="hybrid | cf | content | popular"),
        db: Database = Depends(get_db),
        service: RecommenderService = Depends(get_service),
    ):
        """Recomendações personalizadas. Usuários sem avaliações recebem populares
        (filtrados pelos gêneros favoritos, se houver)."""
        user = db.get_user(user_id)
        if user is None:
            raise HTTPException(404, "Usuário não encontrado")
        recs = service.model().recommend(user_id, n, strategy, user["preferred_genres"])
        return {"user_id": user_id, "strategy": strategy, "recommendations": recs}

    return app


app = create_app()
