import pandas as pd
import pytest

from bookverse.data import inspect_and_load


def test_inspection_reports_actual_schema_and_relationships(tmp_path):
    pd.DataFrame({"Book-Title": ["One"], "ISBN": ["x"]}).to_csv(tmp_path / "Books.csv", index=False)
    pd.DataFrame({"ISBN": ["x"], "User-ID": [1], "Book-Rating": [8]}).to_csv(tmp_path / "Ratings.csv", index=False)
    pd.DataFrame({"User-ID": [1], "Location": ["Somewhere"]}).to_csv(tmp_path / "Users.csv", index=False)

    frames, report = inspect_and_load(tmp_path)
    assert list(frames) == ["books", "ratings", "users"]
    assert report["datasets"]["books"]["columns"][0]["name"] == "Book-Title"
    assert report["relationships"]["books_to_ratings"]["joinable"] is True
    assert report["relationships"]["books_to_users"]["joinable"] is False


def test_missing_dataset_is_reported_without_assuming_schema(tmp_path):
    with pytest.raises(FileNotFoundError, match="Books.csv"):
        inspect_and_load(tmp_path)


def test_missing_title_column_reports_actual_columns(tmp_path):
    pd.DataFrame({"Identifier": ["x"]}).to_csv(tmp_path / "Books.csv", index=False)
    pd.DataFrame({"ISBN": ["x"]}).to_csv(tmp_path / "Ratings.csv", index=False)
    pd.DataFrame({"User-ID": [1]}).to_csv(tmp_path / "Users.csv", index=False)
    with pytest.raises(ValueError, match="Identifier"):
        inspect_and_load(tmp_path)
