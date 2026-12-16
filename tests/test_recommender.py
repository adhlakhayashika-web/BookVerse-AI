import pandas as pd
import pytest

from bookverse.data import prepare_books, resolve_columns
from bookverse.recommender import BookRecommender, load_model, save_model


@pytest.fixture
def books():
    return pd.DataFrame(
        {
            "Book-Title": ["The Forest Path", "Forest Stories", "Ocean Worlds", "The Forest Path"],
            "Book-Author": ["A. Writer", "B. Writer", "C. Writer", "A. Writer"],
            "Genre": ["nature fiction", "nature", "science fiction", "nature fiction"],
            "ISBN": ["1", "2", "3", "1"],
            "Year-Of-Publication": [2001, 2002, 2003, 2001],
        }
    )


def test_schema_resolution_uses_real_source_headers(books):
    fields = resolve_columns(books, "books")
    assert fields["title"] == "Book-Title"
    assert fields["author"] == "Book-Author"
    assert fields["isbn"] == "ISBN"


def test_preprocessing_removes_duplicates_and_empty_titles():
    frame = pd.DataFrame({"title": ["  A   Book ", "A Book", " ", None], "author": ["X", "X", "Y", "Z"]})
    clean, features = prepare_books(frame)
    assert clean["_title"].tolist() == ["A Book"]
    assert "title" in features
    assert clean["_document"].iloc[0].count("A Book") == 3
    assert clean["_document"].iloc[0].count("X") == 2


def test_training_builds_sparse_matrix_and_ranks_similar_titles(books):
    engine = BookRecommender.train(books)
    assert engine.matrix.shape[0] == 3
    assert engine.matrix.shape[1] <= 100_000
    assert str(engine.matrix.dtype) == "float32"
    assert engine.matrix.nnz > 0
    result = engine.recommend_by_title("The Forest Path", limit=2)
    assert result["matched"]["title"] == "The Forest Path"
    assert result["recommendations"][0]["title"] == "Forest Stories"


def test_recommendations_deduplicate_same_title_and_author_across_editions():
    frame = pd.DataFrame(
        {
            "title": ["Hamlet.", "Hamlet", "Hamlet", "Macbeth", "Othello"],
            "author": ["William Shakespeare"] * 5,
            "ISBN": ["1", "2", "3", "4", "5"],
        }
    )
    result = BookRecommender.train(frame).recommend_by_title("Hamlet")
    identities = [
        (book["title"].casefold().strip(" ."), book["author"].casefold())
        for book in result["recommendations"]
    ]
    assert len(identities) == len(set(identities))
    assert sum(title == "hamlet" for title, _ in identities) == 1


def test_title_recommendations_diversify_authors_when_alternatives_exist():
    frame = pd.DataFrame(
        {
            "title": [
                "The Forest Path",
                "Forest Stories",
                "Forest Adventure",
                "Forest Tales",
                "Forest Journey",
            ],
            "author": ["A Writer", "A Writer", "B Writer", "C Writer", "D Writer"],
            "ISBN": ["1", "2", "3", "4", "5"],
        }
    )
    result = BookRecommender.train(frame).recommend_by_title("The Forest Path", limit=4)
    authors = [book["author"] for book in result["recommendations"]]
    assert len(authors) == len(set(authors))


def test_author_preferences_can_return_multiple_books_by_requested_author():
    frame = pd.DataFrame(
        {
            "title": ["Forest Story One", "Forest Story Two", "Forest Story Three", "Ocean Book"],
            "author": ["A Writer", "A Writer", "A Writer", "B Writer"],
        }
    )
    result = BookRecommender.train(frame).recommend_by_preferences(
        {"authors": ["A Writer"], "keywords": []},
        limit=3,
    )
    assert len(result) == 3
    assert {book["author"] for book in result} == {"A Writer"}


def test_unknown_title_returns_suggestions_instead_of_wrong_match(books):
    result = BookRecommender.train(books).recommend_by_title("Forest Pat")
    assert result["matched"] is None
    assert result["suggestions"]
    assert result["recommendations"] == []


def test_typo_suggestions_prefer_title_terms_over_single_character_titles():
    frame = pd.DataFrame(
        {
            "title": [
                "E",
                "H",
                "Harry Potter and the Sorcerer's Stone",
                "Harry Potter and the Chamber of Secrets",
            ],
            "author": ["A", "B", "J. K. Rowling", "J. K. Rowling"],
        }
    )
    result = BookRecommender.train(frame).recommend_by_title("harry porter")
    assert result["matched"] is None
    assert any("Harry Potter" in title for title in result["suggestions"])
    assert "E" not in result["suggestions"]
    assert "H" not in result["suggestions"]


def test_preferences_use_supported_fields_and_reject_out_of_vocabulary(books):
    engine = BookRecommender.train(books)
    result = engine.recommend_by_preferences({"genres": ["nature"], "keywords": []}, limit=2)
    assert {book["title"] for book in result} == {"The Forest Path", "Forest Stories"}
    with pytest.raises(LookupError, match="vocabulary"):
        engine.recommend_by_preferences({"keywords": ["nonexistentxyz"]})


def test_missing_preference_field_is_explicit(books):
    frame = books.drop(columns=["Genre"])
    engine = BookRecommender.train(frame)
    with pytest.raises(ValueError, match="unavailable"):
        engine.recommend_by_preferences({"genres": ["mystery"]})


def test_empty_title_rejected(books):
    with pytest.raises(ValueError, match="empty"):
        BookRecommender.train(books).recommend_by_title("   ")


def test_missing_isbn_falls_back_to_title_for_deduplication():
    frame = pd.DataFrame(
        {"title": ["Same title", "Same title", "Another title"], "isbn": [None, None, "3"]}
    )
    clean, _ = prepare_books(frame)
    assert clean["_title"].tolist() == ["Same title", "Another title"]


def test_model_artifact_round_trip(tmp_path, books):
    artifact = tmp_path / "model.joblib"
    save_model(BookRecommender.train(books), artifact)
    loaded = load_model(artifact)
    assert loaded.recommend_by_title("The Forest Path")["recommendations"][0]["title"] == "Forest Stories"
