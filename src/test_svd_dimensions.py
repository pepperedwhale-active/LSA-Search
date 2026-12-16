import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

import joblib

# Load existing data
A = load_npz("data/tfidf_matrix.npz")
vectorizer = joblib.load("data/tfidf_vectorizer.joblib")
papers = pd.read_csv("data/processed_papers.csv")

# Same query as our previous experiment
query = """
Find a Python library for generating invariant signal
representations using wavelets, supporting one-, two-,
and three-dimensional data and GPU acceleration.
"""

# Identify target paper
target = papers[
    papers["title"].str.contains(
        "Kymatio: Scattering Transforms in Python",
        case=False,
        regex=False
    )
]

if target.empty:
    raise ValueError("Target paper not found.")

target_idx = target.index[0]

# Transform query into TF-IDF
q = vectorizer.transform([query])

# Establish TF-IDF baseline
tfidf_scores = cosine_similarity(q, A).flatten()

tfidf_rank = 1 + np.sum(
    tfidf_scores > tfidf_scores[target_idx]
)

print("TF-IDF rank:", tfidf_rank)

# Experiment with different latent dimensions
for k in [400, 500,750]:

    print(f"\n{'=' * 45}")
    print(f"Testing {k} latent dimensions")

    svd = TruncatedSVD(
        n_components=k,
        n_iter=7,
        random_state=42
    )

    D = svd.fit_transform(A)
    q_lsa = svd.transform(q)

    scores = cosine_similarity(q_lsa, D).flatten()

    rank = 1 + np.sum(
        scores > scores[target_idx]
    )

    print("Target rank:", rank)
    print("Target similarity:", scores[target_idx])
    print(
        "Explained variance:",
        svd.explained_variance_ratio_.sum()
    )
