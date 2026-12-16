# Academic Paper Search Engine using TF-IDF and LSA

A search engine for academic papers collected from arXiv which uses TF-IDF and Latent Semantic Analysis (LSA) to retrieve papers based on a natural-language research query.

The project has four main stages:

1. **Data collection:** Collect paper metadata and abstracts from arXiv.
2. **Preprocessing:** Convert abstracts into TF-IDF vectors using unigrams and bigrams.
3. **Dimensionality reduction:** Apply Truncated SVD to reduce the 5,000-dimensional TF-IDF representation to 400 latent dimensions.
4. **Search:** Transform a query into the same latent space and rank papers using cosine similarity.

The dataset currently contains 5,154 papers collected from six arXiv categories, covering 2018–2026.

## Project structure

```text
LSA-Search/
├── README.md
└── src/
    ├── datacollect.py
    ├── preprocessing.py
    ├── dimension_reduction.py
    ├── search.py
    ├── test_svd_dimensions.py
    └── data/
        ├── arxiv_papers.csv
        ├── processed_papers.csv
        ├── tfidf_matrix.npz
        ├── tfidf_vectorizer.joblib
        ├── svd_model.joblib
        └── document_embeddings.npy
```
To use the project, 
Clone the repository and create a virtual environment:

```bash
git clone https://github.com/pepperedwhale-active/LSA-Search.git
cd LSA-Search

python3 -m venv .venv
source .venv/bin/activate
```

Install the following packages:

```bash
pip install numpy pandas scipy scikit-learn joblib arxiv
```

Run the following commands from inside `src/`, since the scripts use relative paths to the `data/` directory.

```bash
cd src
```

To collect papers:

```bash
python datacollect.py
```

To generate the TF-IDF representation:

```bash
python preprocessing.py
```

To perform dimensionality reduction:

```bash
python dimension_reduction.py
```

To start searching:

```bash
python search.py
```

The collection, preprocessing and dimensionality-reduction steps can be skipped when using the generated files already included in the repository. To search, the saved vectorizer, SVD model, and document embeddings must be present.

## Experiments

I experimented with different numbers of latent dimensions to see how they affect retrieval.

In an initial test using a query for the Kymatio paper, the target's rank changed as follows:

| Dimensions | Rank |
|---:|---:|
| 50 | 416 |
| 100 | 118 |
| 200 | 14 |
| 300 | 5 |
| 400 | 1 |
| 500 | 2 |
| 750 | 2 |

I currently use 400 dimensions. This is based on preliminary experiments with a small number of queries, so it is not necessarily the optimal setting for the entire dataset.

## Some loose ends

- Evaluate retrieval quality across a larger set of queries.
- Compare TF-IDF and LSA using retrieval metrics.
- Experiment with combining lexical and latent search.
- Explore neural embeddings for semantic retrieval.

## Technologies

Python, NumPy, pandas, SciPy, scikit-learn, Joblib, and the arxiv Python package.

