"""Testes de integração: API completa (FastAPI + SQLite + modelo)."""
from tests.helpers import ACTION, ROMANCE


def test_health_reports_seeded_data(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "users": 20, "items": 14, "ratings": 200}


def test_genres(client):
    assert client.get("/genres").json() == ["Action", "Comedy", "Romance"]


def test_create_and_get_user(client):
    r = client.post("/users", json={"name": "Ana", "preferred_genres": ["romance"]})
    assert r.status_code == 201
    user = r.json()
    assert user["preferred_genres"] == ["Romance"]  # caixa normalizada
    assert client.get(f"/users/{user['id']}").json() == user


def test_user_not_found(client):
    assert client.get("/users/9999").status_code == 404
    assert client.get("/users/9999/recommendations").status_code == 404


def test_unknown_genre_is_rejected(client):
    r = client.post("/users", json={"preferred_genres": ["Faroeste"]})
    assert r.status_code == 422
    assert "Faroeste" in r.json()["detail"]["unknown"]


def test_create_item_and_search(client):
    r = client.post("/items", json={"title": "Novo Filme", "genres": ["Comedy", "Musical"]})
    assert r.status_code == 201
    item = r.json()
    assert item["genres"] == ["Comedy", "Musical"] and item["n_ratings"] == 0
    assert client.get("/items", params={"search": "novo"}).json()[0]["id"] == item["id"]
    assert "Musical" in client.get("/genres").json()


def test_create_item_requires_title(client):
    assert client.post("/items", json={"title": ""}).status_code == 422


def test_rating_validation(client):
    uid = client.post("/users", json={}).json()["id"]
    assert client.post(f"/users/{uid}/ratings", json={"item_id": 1, "rating": 6}).status_code == 422
    assert client.post(f"/users/{uid}/ratings", json={"item_id": 1, "rating": 3.3}).status_code == 422
    assert client.post(f"/users/{uid}/ratings", json={"item_id": 999, "rating": 4}).status_code == 404
    assert client.post("/users/9999/ratings", json={"item_id": 1, "rating": 4}).status_code == 404


def test_rating_is_upserted(client):
    uid = client.post("/users", json={}).json()["id"]
    client.post(f"/users/{uid}/ratings", json={"item_id": 1, "rating": 2})
    client.post(f"/users/{uid}/ratings", json={"item_id": 1, "rating": 4.5})
    ratings = client.get(f"/users/{uid}/ratings").json()
    assert ratings == [{"item_id": 1, "title": "Action Movie 1", "rating": 4.5}]
    assert client.get(f"/users/{uid}").json()["n_ratings"] == 1


def test_recommendations_for_existing_user(client):
    body = client.get("/users/1/recommendations", params={"n": 3}).json()
    assert body["strategy"] == "hybrid" and len(body["recommendations"]) == 3
    assert body["recommendations"][0]["item_id"] in ACTION
    rated = {r["item_id"] for r in client.get("/users/1/ratings").json()}
    assert not rated & {r["item_id"] for r in body["recommendations"]}


def test_invalid_strategy_returns_422(client):
    assert client.get("/users/1/recommendations", params={"strategy": "x"}).status_code == 422


def test_cold_start_then_preferences_change_recommendations(client):
    uid = client.post("/users", json={"name": "Novo"}).json()["id"]
    base = client.get(f"/users/{uid}/recommendations", params={"n": 3}).json()["recommendations"]
    assert len(base) == 3  # populares, mesmo sem nenhuma avaliação

    r = client.put(f"/users/{uid}/preferences", json={"preferred_genres": ["Romance"]})
    assert r.status_code == 200 and r.json()["preferred_genres"] == ["Romance"]
    recs = client.get(f"/users/{uid}/recommendations", params={"n": 3}).json()["recommendations"]
    assert all("Romance" in x["genres"] for x in recs)


def test_update_preferences_validation(client):
    assert client.put("/users/9999/preferences", json={"preferred_genres": ["Action"]}).status_code == 404
    assert client.put("/users/1/preferences", json={"preferred_genres": ["Nada"]}).status_code == 422


def test_new_ratings_change_recommendations(client):
    """O modelo é retreinado após novas avaliações (invalidação de cache)."""
    uid = client.post("/users", json={}).json()["id"]
    for item in ROMANCE[:4]:
        client.post(f"/users/{uid}/ratings", json={"item_id": item, "rating": 5})
    for item in ACTION[:4]:
        client.post(f"/users/{uid}/ratings", json={"item_id": item, "rating": 1})
    top = client.get(f"/users/{uid}/recommendations", params={"n": 1}).json()["recommendations"][0]
    assert top["item_id"] in ROMANCE  # perfil parecido com o dos fãs de romance


def test_similar_items(client):
    sims = client.get("/items/1/similar", params={"n": 3}).json()
    assert sims and all(s["item_id"] in ACTION for s in sims)
    assert client.get("/items/9999/similar").status_code == 404


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    assert "/users/{user_id}/recommendations" in client.get("/openapi.json").json()["paths"]
