from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from itertools import combinations


def compute_tfidf_similarity(documents: dict) -> dict:
    """
    Compute pairwise TF-IDF cosine similarity between all documents.

    Args:
        documents: dict of {filename: {"raw": str, "processed": str}}

    Returns:
        dict of {(doc1, doc2): similarity_score (0.0–1.0)}
    """
    names = list(documents.keys())
    processed_texts = [documents[n]["processed"] for n in names]

    if len(processed_texts) < 2:
        return {}

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),      # unigrams + bigrams for better matching
        min_df=1,
        sublinear_tf=True        # log normalization for TF
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(processed_texts)
    except ValueError:
        # fallback if vocabulary is empty
        return {(names[i], names[j]): 0.0 for i, j in combinations(range(len(names)), 2)}

    similarity_matrix = cosine_similarity(tfidf_matrix)

    scores = {}
    for i, j in combinations(range(len(names)), 2):
        sim = float(similarity_matrix[i][j])
        scores[(names[i], names[j])] = round(sim, 4)

    return scores
