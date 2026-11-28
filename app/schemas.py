"""Schemas Pydantic (entrada/saída da API). Aparecem na documentação Swagger."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator

Strategy = Literal["hybrid", "cf", "content", "popular"]


def _clean_genres(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    for g in values:
        g = g.strip()
        if not g:
            raise ValueError("gênero não pode ser vazio")
        if "|" in g:
            raise ValueError("gênero não pode conter '|'")
        if g.lower() not in {c.lower() for c in cleaned}:
            cleaned.append(g)
    return cleaned


Genres = Annotated[list[str], AfterValidator(_clean_genres)]


class UserCreate(BaseModel):
    name: str | None = Field(default=None, max_length=100, examples=["Ana"])
    preferred_genres: Genres = Field(default_factory=list, examples=[["Action", "Sci-Fi"]])


class PreferencesUpdate(BaseModel):
    preferred_genres: Genres = Field(examples=[["Comedy", "Drama"]])


class UserOut(BaseModel):
    id: int
    name: str | None
    preferred_genres: list[str]
    n_ratings: int


class ItemCreate(BaseModel):
    title: str = Field(min_length=1, max_length=300, examples=["Meu Filme (2025)"])
    genres: Genres = Field(default_factory=list, examples=[["Drama", "Romance"]])


class ItemOut(BaseModel):
    id: int
    title: str
    genres: list[str]
    avg_rating: float | None
    n_ratings: int


class RatingIn(BaseModel):
    item_id: int
    rating: float = Field(ge=0.5, le=5.0, description="Nota de 0.5 a 5.0, em passos de 0.5")

    @field_validator("rating")
    @classmethod
    def _half_steps(cls, v: float) -> float:
        if (v * 2) != int(v * 2):
            raise ValueError("a nota deve ser múltipla de 0.5")
        return v


class RatingOut(BaseModel):
    item_id: int
    title: str
    rating: float


class RecommendationOut(BaseModel):
    item_id: int
    title: str
    genres: list[str]
    score: float
    reason: str


class RecommendationsResponse(BaseModel):
    user_id: int
    strategy: Strategy
    recommendations: list[RecommendationOut]
