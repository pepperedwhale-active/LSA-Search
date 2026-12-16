
import numpy as np
import joblib

from scipy.sparse import load_npz
from sklearn.decomposition import TruncatedSVD

# TF-IDF matrix
tfidf_matrix = load_npz("data/tfidf_matrix.npz")

print("Original matrix shape:", tfidf_matrix.shape)

# number of latent dimensions
k = min(400, min(tfidf_matrix.shape) - 1)

if k < 1:
    raise ValueError("Not enough data to perform SVD.")

print(f"Reducing to {k} dimensions...")

# Truncated SVD
svd = TruncatedSVD(
    n_components=k,
    n_iter=7,
    random_state=42
)

document_embeddings = svd.fit_transform(tfidf_matrix)


np.save("data/document_embeddings.npy", document_embeddings)
joblib.dump(svd, "data/svd_model.joblib")

print("Reduced matrix shape:", document_embeddings.shape)
print(
    "Cumulative explained variance:",
    svd.explained_variance_ratio_.sum()
)

print("Top 10 singular values:")
print(svd.singular_values_[:10])

print("SVD completed successfully!")
