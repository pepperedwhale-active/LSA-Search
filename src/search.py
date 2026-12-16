
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics.pairwise import cosine_similarity

vectorizer = joblib.load("data/tfidf_vectorizer.joblib")
svd = joblib.load("data/svd_model.joblib")

document_embeddings = np.load("data/document_embeddings.npy")
papers = pd.read_csv("data/processed_papers.csv")

def search_papers(query, top_k=5):


    query_tfidf = vectorizer.transform([query])

    if query_tfidf.nnz == 0:
        print("No known vocabulary terms found in query.")
        return

    query_embedding = svd.transform(query_tfidf)


    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    ).flatten()

    top_indices = np.argsort(scores)[::-1][:top_k]

    for rank, idx in enumerate(top_indices, start=1):

        paper = papers.iloc[idx]

        print(f"\n{'=' * 60}")
        print(f"Rank: {rank}")
        print(f"Similarity: {scores[idx]:.4f}")
        print(f"Title: {paper['title']}")
        print(f"Authors: {paper['authors']}")
        print(f"Published: {paper['published']}")
        print(f"URL: {paper['url']}")
        print(f"Abstract: {paper['abstract'][:400]}...")


while True:

    query = input("\nEnter your research query (or 'exit'): ")

    if query.lower().strip() == "exit":
        break

    if not query.strip():
        continue

    search_papers(query)
