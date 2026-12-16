# BookVerse AI

BookVerse AI is an explainable, content-based book discovery application. It uses
TF-IDF vectors and cosine similarity; it does not implement collaborative
filtering or deep learning.

## Architecture

```text
Books.csv + Ratings.csv + Users.csv
              |
       Schema inspection
              |
       Cleaning and feature engineering
              |
       TF-IDF (sparse matrix)
              |
       Joblib artifact (vectorizer + matrix + book records)
              |
 FastAPI title/preference endpoints  <-->  HTML/CSS/JavaScript UI
```

Ratings and users are loaded, inspected, and checked for relationships to the
books dataset. The initial recommendation model is content-based, so neither
ratings nor user profiles are used to claim personalized collaborative
recommendations. Ratings can support a future hybrid model.

## Project layout

- `data/raw/`: place the supplied `Books.csv`, `Ratings.csv`, and `Users.csv`
  here. Raw data is not included in this project.
- `data/processed/`: generated dataset inspection report.
- `artifacts/`: generated Joblib model artifact.
- `scripts/train.py`: inspect inputs, preprocess books, and train/save TF-IDF.
- `src/bookverse/data.py`: CSV loading, schema discovery, validation, and
  preprocessing.
- `src/bookverse/recommender.py`: title matching and content-based rankings.
- `src/bookverse/api.py`: FastAPI endpoints and static frontend hosting.
- `frontend/`: responsive browser interface.
- `tests/`: focused preprocessing, ranking, validation, and API tests.

## Setup

Use Python 3.10 or later. From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy the three supplied CSV files into `data/raw/` using these filenames:

```text
data/raw/Books.csv
data/raw/Ratings.csv
data/raw/Users.csv
```

Run schema inspection and model training:

```powershell
python scripts/train.py
```

The script prints each file's discovered column names, data types, row count,
missing values, exact duplicate count, and available book-rating/user
relationships. It writes the report to `data/processed/data_report.json`.
Column names are resolved using recognized semantic aliases, and common CSV
delimiters are detected from the files. Missing required book-title columns
stop training with actionable errors. The generated report is based on the
actual input files; no evaluation metrics are assumed.

Start the application:

```powershell
uvicorn bookverse.api:app --app-dir src --reload
```

Open <http://127.0.0.1:8000>. Interactive API documentation is at
<http://127.0.0.1:8000/docs>. The model is loaded lazily from
`artifacts/bookverse.joblib`; if training has not completed, recommendation
endpoints return HTTP 503 with a setup hint while `/api/health` remains
available.

### Render deployment

The repository includes a trained model artifact at
`artifacts/bookverse.joblib`; raw CSV files are not included. In Render, set the
service Root Directory to the repository root, use `pip install -r
requirements.txt` as the build command, and use this start command:

```bash
uvicorn bookverse.api:app --app-dir src --host 0.0.0.0 --port $PORT
```

Leave `BOOKVERSE_ARTIFACT` unset to use the default artifact path, or set it to
the artifact's actual absolute path if you store it elsewhere. After deploy,
check `/api/health` and confirm `model_loaded` is `true`.

### Configuration

Optional environment variables:

- `BOOKVERSE_DATA_DIR`: raw CSV directory (default `data/raw`).
- `BOOKVERSE_ARTIFACT`: model file (default `artifacts/bookverse.joblib`).
- `BOOKVERSE_REPORT`: inspection report (default
  `data/processed/data_report.json`).

## Data processing and feature engineering

The loader inspects the actual CSV headers and resolves common variations of
title, ISBN, author, publisher, publication year, user ID, and rating fields.
It preserves original source column names in the inspection report. Exact
duplicate rows are removed from each dataset. Blank titles are discarded;
remaining titles and available textual features are whitespace-normalized.
Books are deduplicated by ISBN when available, otherwise by normalized title.

Only fields found in the actual books file are used. Title and any available
author, publisher, genre/category, subject/topic, description, and keyword
fields form the document. The title is repeated in the document to give it
additional influence. Ratings and user data are inspected but excluded from
content similarity.

For the supplied dataset version inspected during development, `Books.csv`
had `ISBN`, `Title`, `Author`, `Year`, and `Publisher` columns; `Ratings.csv`
had `User-ID`, `ISBN`, and `Rating`; and `Users.csv` had `User-ID` and `Age`.
The books file has no genre, topic, or description columns, so genre/topic
preferences are not supported by this trained model. Author preferences and
keywords that occur in the available title, author, or publisher text can be
used.

## Recommendation method

For a term `t` in document `d`, TF-IDF is:

```text
tfidf(t, d) = tf(t, d) * idf(t)
idf(t) = log((1 + N) / (1 + df(t))) + 1
```

`tf` measures term frequency, `df` counts documents containing the term, and
`N` is the number of books. Scikit-learn normalizes vectors by default. The
result is a sparse matrix: most terms are absent from most books, so storing
only non-zero values saves memory.

For vectors `a` and `b`, cosine similarity is:

```text
cosine(a, b) = (a · b) / (||a|| * ||b||)
```

The artifact stores the fitted vectorizer and sparse float32 TF-IDF matrix, not
a dense all-pairs similarity matrix. The vocabulary is capped at 100,000
features to keep the serving model smaller. Title text is weighted most
strongly, author text is secondary, and publisher text is a lighter signal.
Title-based results limit repeated authors when alternatives are available;
explicit author preference searches can still return multiple books by that
author. For each request, the query is compared against the stored matrix only.
This avoids recomputing the full book-by-book matrix at API request time.

### Ranking pseudocode

```text
load and inspect all CSVs
clean books and identify available textual fields
fit TF-IDF on one document per clean book
save vectorizer, sparse matrix, schema metadata, and book records

for a title request:
    resolve exact title, else rank likely title matches
    compare its stored vector with all book vectors
    exclude the selected book and return top-scoring records

for a preference request:
    verify requested fields exist and query has in-vocabulary terms
    vectorize preference text and compare with all book vectors
    return top-scoring records
```

## API

- `GET /api/health`: reports service and artifact load status.
- `GET /api/recommendations/title?title=...&limit=10`: similar books by title.
- `POST /api/recommendations/preferences`: recommendations from supported
  author, genre, topic, and keyword preferences.

Preference request example:

```json
{
  "authors": ["Ursula K. Le Guin"],
  "genres": ["science fiction"],
  "topics": [],
  "keywords": ["anthropology"],
  "limit": 10
}
```

Unsupported requested fields and preferences with no terms found in the fitted
vocabulary produce explicit client errors rather than arbitrary results. The
title endpoint includes a best-match suggestion when it cannot resolve the
requested title.

## Testing and evaluation

Run the focused automated suite:

```powershell
python -m pytest
```

Tests use temporary in-memory-like CSV fixtures to verify schema discovery,
cleaning, sparse feature extraction, ranking, invalid titles, preferences,
health, and API error/success responses. Fixtures verify program behavior;
they are not the supplied project dataset and do not establish model quality.

There is no ground-truth relevance dataset in the workspace, so accuracy,
precision, recall, and recommendation quality are not reported. With
independently judged relevance labels, ranking can later be evaluated using
Precision@K, Recall@K, MAP, or NDCG. Do not treat user ratings as relevance
labels without defining and validating the evaluation protocol.

## Limitations and future work

- Content-based results depend on descriptive book fields being present and
  populated. If the dataset contains only titles, recommendations will be
  driven by title terms alone.
- This version does not learn individual user taste from ratings or user
  profiles; preference queries are user-supplied content searches.
- Title matching suggests candidates for misspellings but does not silently
  substitute a potentially incorrect book.
- Large-catalog deployments may need approximate nearest-neighbor indexing,
  incremental training, and artifact versioning.
- Possible next steps include a measured hybrid model using ratings, explicit
  user profiles, richer metadata, relevance judgments, and recommendation
  diversity controls.

## Viva summary

BookVerse AI turns each book's available text into a TF-IDF vector, where common
terms are down-weighted and informative terms are emphasized. It ranks books
by cosine similarity to a selected title or to a user's supported preference
text. Preprocessing/training are separate from FastAPI serving; a Joblib
artifact avoids fitting the model for every request. The system is explainable
and content-based, and its real-data behavior can only be assessed after the
actual CSVs are added and evaluated.
