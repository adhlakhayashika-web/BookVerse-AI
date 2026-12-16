"""Dataset inspection and preparation for BookVerse AI."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


ALIASES = {
    "title": ("book title", "book name", "title", "name"),
    "isbn": ("isbn", "book id", "book identifier"),
    "author": ("book author", "author", "authors", "writer"),
    "publisher": ("publisher", "publishing house"),
    "year": ("year of publication", "publication year", "year"),
    "user_id": ("user id", "userid", "user"),
    "rating": ("book rating", "rating", "ratings", "score"),
    "genre": ("genre", "genres", "category", "categories", "subject", "subjects"),
    "topic": ("topic", "topics", "description", "summary", "book summary"),
    "keywords": ("keywords", "keyword", "tags", "tag"),
}
TEXT_FIELDS = ("title", "author", "publisher", "genre", "topic", "keywords")


def _normalized_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).strip().lower()).strip()


def resolve_columns(frame: pd.DataFrame, dataset: str) -> dict[str, str | None]:
    """Map recognized semantic fields to actual source column names."""
    normalized = {_normalized_name(column): str(column) for column in frame.columns}
    aliases = ("title", "isbn", "author", "publisher", "year") if dataset == "books" else (
        ("user_id", "isbn", "rating") if dataset == "ratings" else ("user_id",)
    )
    result: dict[str, str | None] = {}
    for field in aliases:
        result[field] = next(
            (normalized[_normalized_name(alias)] for alias in ALIASES[field]
             if _normalized_name(alias) in normalized),
            None,
        )
    if dataset == "books":
        for field in ("genre", "topic", "keywords"):
            result[field] = next(
                (normalized[_normalized_name(alias)] for alias in ALIASES[field]
                 if _normalized_name(alias) in normalized),
                None,
            )
        # A description-like column may have a dataset-specific name.
        if result["topic"] is None:
            result["topic"] = next(
                (str(column) for column in frame.columns
                 if any(word in _normalized_name(column) for word in ("description", "summary", "subject"))),
                None,
            )
    return result


def _read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as source:
                sample = source.read(8192)
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            return pd.read_csv(path, sep=delimiter, low_memory=False, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except csv.Error:
            return pd.read_csv(path, low_memory=False, encoding=encoding)
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Could not decode {path}")


def _inspect(frame: pd.DataFrame, path: Path, dataset: str) -> dict[str, Any]:
    return {
        "file": path.name,
        "rows": int(len(frame)),
        "columns": [
            {
                "name": str(column),
                "dtype": str(frame[column].dtype),
                "missing": int(frame[column].isna().sum()),
            }
            for column in frame.columns
        ],
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "resolved_fields": resolve_columns(frame, dataset),
    }


def inspect_and_load(data_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load the three required CSV files and return actual schema diagnostics."""
    filenames = {"books": "Books.csv", "ratings": "Ratings.csv", "users": "Users.csv"}
    frames: dict[str, pd.DataFrame] = {}
    report: dict[str, Any] = {"datasets": {}, "relationships": {}}
    missing = [name for name in filenames.values() if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required dataset file(s) in {data_dir}: {', '.join(missing)}. "
            "Add Books.csv, Ratings.csv, and Users.csv before training."
        )

    for dataset, filename in filenames.items():
        path = data_dir / filename
        frame = _read_csv(path)
        if len(frame.columns) == 0:
            raise ValueError(f"{filename} has no columns.")
        frames[dataset] = frame
        report["datasets"][dataset] = _inspect(frame, path, dataset)

    book_fields = report["datasets"]["books"]["resolved_fields"]
    if book_fields["title"] is None:
        raise ValueError(
            "Books.csv must contain a recognizable book title column. "
            f"Actual columns: {list(frames['books'].columns)}"
        )

    for dataset in ("ratings", "users"):
        fields = report["datasets"][dataset]["resolved_fields"]
        report["relationships"][f"books_to_{dataset}"] = _relationship_summary(
            frames["books"], frames[dataset], book_fields, fields
        )
    return frames, report


def _relationship_summary(
    books: pd.DataFrame,
    other: pd.DataFrame,
    book_fields: dict[str, str | None],
    other_fields: dict[str, str | None],
) -> dict[str, Any]:
    book_key = book_fields.get("isbn")
    other_key = other_fields.get("isbn") or other_fields.get("user_id")
    # Users have a user identifier and cannot be related to books without a
    # user-level field in the book table; report that accurately.
    if book_key is None or other_key is None or other_key == other_fields.get("user_id"):
        return {"joinable": False, "reason": "No shared book identifier was found."}
    left = books[book_key].dropna().astype(str)
    right = other[other_key].dropna().astype(str)
    shared = set(left).intersection(right)
    return {
        "joinable": True,
        "shared_identifier": {"books": book_key, "other": other_key},
        "distinct_books_with_match": len(set(left).intersection(shared)),
        "distinct_other_ids_matching": len(shared),
    }


def _clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def prepare_books(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Clean book records and construct documents from available text fields."""
    fields = resolve_columns(frame, "books")
    title_column = fields["title"]
    if title_column is None:
        raise ValueError(f"No recognizable title column in book columns: {list(frame.columns)}")

    books = frame.drop_duplicates().copy()
    books["_title"] = books[title_column].map(_clean_text)
    books = books[books["_title"].ne("")].copy()
    books["_title_key"] = books["_title"].str.casefold()
    key_column = fields["isbn"]
    if key_column:
        isbn_values = books[key_column].map(_clean_text)
        dedup_key = isbn_values.where(isbn_values.ne(""), books["_title_key"])
    else:
        dedup_key = books["_title_key"]
    books = books.loc[~dedup_key.duplicated()].copy().reset_index(drop=True)

    available_text_fields: list[str] = []
    for semantic in TEXT_FIELDS:
        column = fields.get(semantic)
        if column and column not in available_text_fields:
            available_text_fields.append(column)
    if title_column not in available_text_fields:
        available_text_fields.insert(0, title_column)

    for column in available_text_fields:
        books[column] = books[column].map(_clean_text)

    field_weights = {
        "title": 3,
        "author": 2,
        "genre": 2,
        "topic": 2,
        "keywords": 2,
        "publisher": 1,
    }
    weighted_columns: list[str] = []
    seen_columns: set[str] = set()
    for semantic, weight in field_weights.items():
        column = fields.get(semantic)
        if column and column not in seen_columns:
            weighted_columns.extend([column] * weight)
            seen_columns.add(column)

    books["_document"] = books.apply(
        lambda row: " ".join(
            row[column] for column in weighted_columns
        ).strip(),
        axis=1,
    )
    books["_title"] = books[title_column]
    return books, available_text_fields


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
