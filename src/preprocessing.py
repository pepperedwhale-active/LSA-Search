import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

#load papers
df = pd.read_csv("data/arxiv_papers.csv")


df = df.dropna(subset=["abstract"])
df = df.drop_duplicates(subset=["id"])

print("Number of papers:", len(df))

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
)

tfidf_matrix = vectorizer.fit_transform(df["abstract"])

joblib.dump(vectorizer, "data/tfidf_vectorizer.joblib")

print("TF-IDF matrix shape:", tfidf_matrix.shape)
print("Vocabulary size:", len(vectorizer.get_feature_names_out()))

from scipy.sparse import save_npz

save_npz("data/tfidf_matrix.npz", tfidf_matrix)
df.to_csv("data/processed_papers.csv", index=False)

print("TF-IDF representation saved.")
