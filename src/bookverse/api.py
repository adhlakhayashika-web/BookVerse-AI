"""FastAPI application for the BookVerse AI recommender."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from bookverse.recommender import BookRecommender, load_model


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_PATH = Path(os.getenv("BOOKVERSE_ARTIFACT", ROOT / "artifacts" / "bookverse.joblib"))
_model: BookRecommender | None = None
_model_error: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _model, _model_error
    try:
        _model = load_model(ARTIFACT_PATH)
        _model_error = None
    except (FileNotFoundError, TypeError) as error:
        _model = None
        _model_error = str(error)
    yield


app = FastAPI(
    title="BookVerse AI",
    description="Content-based book recommendations using TF-IDF and cosine similarity.",
    version="1.0.0",
    lifespan=lifespan,
)


class PreferenceRequest(BaseModel):
    authors: list[str] = Field(default_factory=list, max_length=20)
    genres: list[str] = Field(default_factory=list, max_length=20)
    topics: list[str] = Field(default_factory=list, max_length=20)
    keywords: list[str] = Field(default_factory=list, max_length=30)
    limit: int = Field(default=10, ge=1, le=50)

    @model_validator(mode="after")
    def require_preference(self):
        if not any(value.strip() for group in (self.authors, self.genres, self.topics, self.keywords) for value in group):
            raise ValueError("Provide at least one non-empty preference.")
        return self


def _require_model() -> BookRecommender:
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=_model_error or "Recommendation model is not loaded. Train the model first.",
        )
    return _model


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_error": _model_error,
    }


@app.get("/api/recommendations/title")
def recommend_title(
    title: Annotated[str, Query(min_length=1, max_length=300)],
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> dict:
    try:
        result = _require_model().recommend_by_title(title, limit)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if result["matched"] is None:
        raise HTTPException(
            status_code=404,
            detail={
                "message": "No exact book title match was found.",
                "suggestions": result["suggestions"],
            },
        )
    return result


@app.post("/api/recommendations/preferences")
def recommend_preferences(request: PreferenceRequest) -> dict:
    try:
        results = _require_model().recommend_by_preferences(
            request.model_dump(exclude={"limit"}),
            request.limit,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except LookupError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"preferences": request.model_dump(exclude={"limit"}), "recommendations": results}


FRONTEND_DIR = ROOT / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
