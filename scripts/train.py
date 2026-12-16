"""Inspect datasets, preprocess book text, and train the TF-IDF model."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bookverse.data import inspect_and_load, write_report
from bookverse.recommender import BookRecommender, save_model


def main() -> None:
    data_dir = Path(os.getenv("BOOKVERSE_DATA_DIR", ROOT / "data" / "raw"))
    artifact_path = Path(os.getenv("BOOKVERSE_ARTIFACT", ROOT / "artifacts" / "bookverse.joblib"))
    report_path = Path(os.getenv("BOOKVERSE_REPORT", ROOT / "data" / "processed" / "data_report.json"))
    try:
        frames, report = inspect_and_load(data_dir)
        write_report(report, report_path)
        model = BookRecommender.train(frames["books"])
    except (FileNotFoundError, UnicodeDecodeError, ValueError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    report["model"] = {
        "books_after_cleaning": len(model.records),
        "text_feature_columns": model.feature_columns,
        "vocabulary_size": len(model.vectorizer.vocabulary_),
        "tfidf_matrix_shape": list(model.matrix.shape),
        "tfidf_matrix_nonzero_values": int(model.matrix.nnz),
    }
    write_report(report, report_path)
    save_model(model, artifact_path)
    print(f"Dataset inspection report: {report_path}")
    print(f"Model artifact: {artifact_path}")
    for name, details in report["datasets"].items():
        print(
            f"{name}: {details['rows']} rows, "
            f"{len(details['columns'])} columns, "
            f"{details['exact_duplicate_rows']} exact duplicate rows"
        )
        print("  columns:", ", ".join(column["name"] for column in details["columns"]))
        print("  resolved fields:", details["resolved_fields"])
    print(
        f"Trained content model on {len(model.records)} cleaned books; "
        f"TF-IDF matrix shape={model.matrix.shape}, vocabulary={len(model.vectorizer.vocabulary_)}."
    )
    print("No recommendation-quality metric was computed because no relevance labels were supplied.")


if __name__ == "__main__":
    main()
