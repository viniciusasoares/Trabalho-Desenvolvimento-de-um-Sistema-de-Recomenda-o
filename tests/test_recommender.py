"""Testes unitários do modelo de recomendação (sem API, sem banco)."""
import pytest

from app.recommender import HybridRecommender
from tests.helpers import ACTION, ROMANCE, synthetic_items, synthetic_ratings


@pytest.fixture(scope="module")
def model():
    return HybridRecommender().fit(synthetic_items(), synthetic_ratings())


def ids(recs):
    return [r["item_id"] for r in recs]


def test_never_recommends_already_rated_items(model):
    seen = set(model.user_ratings[1])
    for strategy in ("hybrid", "cf", "content", "popular"):
        assert not seen & set(ids(model.recommend(1, n=20, strategy=strategy)))


@pytest.mark.parametrize("strategy", ["hybrid", "cf", "content"])
def test_action_fan_gets_action_first(model, strategy):
    top = model.recommend(1, n=1, strategy=strategy)[0]
    assert top["item_id"] in ACTION


def test_romance_fan_gets_romance_first(model):
    top = model.recommend(11, n=1, strategy="hybrid")[0]
    assert top["item_id"] in ROMANCE


def test_cold_start_user_gets_popular_items(model):
    recs = model.recommend(999, n=5)
    assert len(recs) == 5
    assert recs[0]["reason"] == "Bem avaliado pela comunidade"


def test_cold_start_respects_preferred_genres(model):
    recs = model.recommend(999, n=3, preferred_genres=["romance"])  # case-insensitive
    assert all("Romance" in r["genres"] for r in recs)
    assert "gêneros favoritos" in recs[0]["reason"]


def test_n_limits_results_and_scores_sorted(model):
    recs = model.recommend(1, n=3)
    assert len(recs) == 3
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)


def test_cf_reason_mentions_rated_movie(model):
    rec = model.recommend(1, n=1, strategy="cf")[0]
    assert rec["reason"].startswith("Parecido com")


def test_invalid_strategy_raises(model):
    with pytest.raises(ValueError):
        model.recommend(1, strategy="magia")


def test_similar_items_share_genre(model):
    sims = model.similar_items(1, n=3)
    assert sims and all(s["item_id"] in ACTION and s["item_id"] != 1 for s in sims)


def test_similar_items_unknown_item(model):
    with pytest.raises(KeyError):
        model.similar_items(12345)


def test_empty_model_does_not_crash():
    m = HybridRecommender().fit([], [])
    assert m.recommend(1) == []
