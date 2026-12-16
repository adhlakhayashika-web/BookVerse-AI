import pandas as pd
from fastapi.testclient import TestClient

from bookverse.api import app
from bookverse.recommender import BookRecommender


def test_api_health_and_recommendation_routes(monkeypatch):
    from bookverse import api

    model = BookRecommender.train(
        pd.DataFrame(
            {
                "title": ["Red Planet", "Blue Planet", "Quiet Garden"],
                "author": ["A", "B", "C"],
            }
        )
    )
    monkeypatch.setattr(api, "load_model", lambda _: model)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["model_loaded"] is True
        homepage = client.get("/")
        assert homepage.status_code == 200
        assert "BookVerse AI" in homepage.text
        found = client.get("/api/recommendations/title", params={"title": "Red Planet"})
        assert found.status_code == 200
        assert found.json()["recommendations"][0]["title"] == "Blue Planet"
        assert client.get("/api/recommendations/title", params={"title": "No such novel"}).status_code == 404
        pref = client.post(
            "/api/recommendations/preferences",
            json={"keywords": ["planet"]},
        )
        assert pref.status_code == 200
        unsupported = client.post("/api/recommendations/preferences", json={"genres": ["mystery"]})
        assert unsupported.status_code == 422


def test_api_returns_service_unavailable_without_artifact(monkeypatch):
    from bookverse import api

    def missing_model(_):
        raise FileNotFoundError("Model artifact not found.")

    monkeypatch.setattr(api, "load_model", missing_model)
    with TestClient(app) as client:
        assert client.get("/api/recommendations/title", params={"title": "Anything"}).status_code == 503
