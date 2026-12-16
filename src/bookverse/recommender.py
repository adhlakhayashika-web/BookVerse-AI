"""Explainable TF-IDF and cosine-similarity recommendation engine."""

from __future__ import annotations

import re
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from bookverse.data import prepare_books, resolve_columns


class BookRecommender:
    def __init__(
        self,
        vectorizer: TfidfVectorizer,
        matrix: Any,
        records: list[dict[str, Any]],
        fields: dict[str, str | None],
        feature_columns: list[str],
    ) -> None:
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.records = records
        self.fields = fields
        self.feature_columns = feature_columns

    @classmethod
    def train(cls, books_frame) -> "BookRecommender":
        clean_books, feature_columns = prepare_books(books_frame)
        if clean_books.empty:
            raise ValueError("No books with a non-empty title remain after preprocessing.")
        vectorizer = TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_features=100_000,
            dtype=np.float32,
        )
        matrix = vectorizer.fit_transform(clean_books["_document"].tolist())
        fields = resolve_columns(books_frame, "books")
        records: list[dict[str, Any]] = []
        for _, row in clean_books.iterrows():
            record: dict[str, Any] = {"title": str(row["_title"])}
            for semantic in ("isbn", "author", "publisher", "year", "genre", "topic", "keywords"):
                column = fields.get(semantic)
                if column:
                    value = row.get(column)
                    if value is not None and not (isinstance(value, float) and np.isnan(value)):
                        record[semantic] = str(value).strip()
            records.append(record)
        return cls(vectorizer, matrix, records, fields, feature_columns)

    @staticmethod
    def _normalize_title(title: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()

    def _rank(
        self,
        query_vector,
        exclude_index: int | None,
        limit: int,
        diversify_by_author: bool = True,
    ) -> list[dict[str, Any]]:
        scores = linear_kernel(query_vector, self.matrix).ravel()
        if exclude_index is not None:
            scores[exclude_index] = -1.0
        ranked = np.argsort(-scores)
        results = []
        deferred: list[dict[str, Any]] = []
        seen_books: set[tuple[str, str]] = set()
        seen_authors: set[str] = set()
        for index in ranked:
            if scores[index] <= 0 or len(results) >= limit:
                break
            record = self.records[int(index)]
            identity = (
                self._normalize_title(record["title"]),
                self._normalize_title(record.get("author", "")),
            )
            if identity in seen_books:
                continue
            seen_books.add(identity)
            recommendation = {**record, "similarity": round(float(scores[index]), 6)}
            author = identity[1]
            if diversify_by_author and author and author in seen_authors:
                deferred.append(recommendation)
                continue
            results.append(recommendation)
            if author:
                seen_authors.add(author)
        if len(results) < limit:
            results.extend(deferred[: limit - len(results)])
        return results

    def recommend_by_title(self, title: str, limit: int = 10) -> dict[str, Any]:
        query = title.strip()
        if not query:
            raise ValueError("Book title must not be empty.")
        normalized = self._normalize_title(query)
        title_keys = [self._normalize_title(record["title"]) for record in self.records]
        exact = [i for i, key in enumerate(title_keys) if key == normalized]
        if not exact:
            contains = [
                i
                for i, key in enumerate(title_keys)
                if (len(normalized) >= 3 and normalized in key) or (len(key) >= 4 and key in normalized)
            ]
            suggestions = [self.records[i]["title"] for i in contains[:5]]
            if not suggestions:
                suggestions = self._suggest_titles(query)
            return {"matched": None, "suggestions": suggestions, "recommendations": []}

        selected = exact[0]
        return {
            "matched": self.records[selected],
            "suggestions": [],
            "recommendations": self._rank(self.matrix[selected], selected, limit),
        }

    def _suggest_titles(self, query: str, limit: int = 5) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", query.casefold())
        terms = [
            term
            for term in self.vectorizer.vocabulary_
            if " " not in term and len(term) >= 4
        ]
        variants = {query}
        for position, token in enumerate(tokens):
            if len(token) < 4:
                continue
            close_terms = get_close_matches(token, terms, n=6, cutoff=0.8)
            for close_term in close_terms:
                if close_term == token:
                    continue
                corrected = tokens.copy()
                corrected[position] = close_term
                variants.add(" ".join(corrected))

        scores_by_title: dict[str, float] = {}
        candidate_count = min(20, len(self.records))
        for variant in variants:
            query_vector = self.vectorizer.transform([variant])
            if query_vector.nnz == 0:
                continue
            scores = linear_kernel(query_vector, self.matrix).ravel()
            top_indices = np.argpartition(scores, -candidate_count)[-candidate_count:]
            for index in top_indices:
                score = float(scores[index])
                if score <= 0:
                    continue
                book_title = self.records[int(index)]["title"]
                scores_by_title[book_title] = max(scores_by_title.get(book_title, 0.0), score)

        return [
            title
            for title, _ in sorted(scores_by_title.items(), key=lambda item: item[1], reverse=True)[:limit]
        ]

    def recommend_by_preferences(
        self,
        preferences: dict[str, list[str]],
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        semantic_to_record_field = {
            "authors": "author",
            "genres": "genre",
            "topics": "topic",
            "keywords": "keywords",
        }
        parts: list[str] = []
        unsupported: list[str] = []
        for request_field, record_field in semantic_to_record_field.items():
            values = [str(value).strip() for value in preferences.get(request_field, []) if str(value).strip()]
            if not values:
                continue
            if record_field != "keywords" and not self.fields.get(record_field):
                unsupported.append(request_field)
            else:
                parts.extend(values)
        if unsupported:
            raise ValueError(
                f"Preference fields are unavailable in this dataset: {', '.join(unsupported)}. "
                f"Available fields: {', '.join(self.supported_preferences())}."
            )
        if not parts:
            raise ValueError("Provide at least one non-empty supported preference.")
        query_vector = self.vectorizer.transform([" ".join(parts)])
        if query_vector.nnz == 0:
            raise LookupError("None of the preference terms occur in the book text vocabulary.")
        return self._rank(
            query_vector,
            None,
            limit,
            diversify_by_author=not any(
                str(author).strip() for author in preferences.get("authors", [])
            ),
        )

    def supported_preferences(self) -> list[str]:
        supported = ["keywords"]
        for field, request_field in (
            ("author", "authors"),
            ("genre", "genres"),
            ("topic", "topics"),
        ):
            if self.fields.get(field):
                supported.append(request_field)
        return supported


def save_model(model: BookRecommender, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_model(path: Path) -> BookRecommender:
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {path}. Run `python scripts/train.py` first.")
    model = joblib.load(path)
    if not isinstance(model, BookRecommender):
        raise TypeError(f"Artifact at {path} is not a compatible BookVerse AI model.")
    return model
