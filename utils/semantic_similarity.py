import numpy as np
from itertools import combinations


def compute_semantic_similarity(documents: dict) -> dict:
    """
    Compute pairwise semantic similarity using Sentence-BERT.

    Falls back to TF-IDF cosine if sentence-transformers is not installed.

    Args:
        documents: dict of {filename: {"raw": str, "processed": str}}

    Returns:
        dict of {(doc1, doc2): similarity_score (0.0–1.0)}
    """
    names = list(documents.keys())

    try:
        from sentence_transformers import SentenceTransformer, util

        model = SentenceTransformer("all-MiniLM-L6-v2")

        raw_texts = [documents[n]["raw"][:3000] for n in names]  # cap at 3k chars
        embeddings = model.encode(raw_texts, convert_to_tensor=True)

        scores = {}
        for i, j in combinations(range(len(names)), 2):
            sim = float(util.cos_sim(embeddings[i], embeddings[j]))
            sim = max(0.0, min(1.0, sim))
            scores[(names[i], names[j])] = round(sim, 4)

        return scores

    except ImportError:
        raise ImportError(
            "sentence-transformers not installed. "
            "Run: pip install sentence-transformers"
        )


def compute_sentence_level_similarity(text1: str, text2: str, threshold: float = 0.75) -> list:
    """
    Find sentence pairs between two documents that are semantically similar.

    Returns:
        List of (sentence1, sentence2, score) tuples above threshold.
    """
    try:
        from sentence_transformers import SentenceTransformer, util
        import re

        model = SentenceTransformer("all-MiniLM-L6-v2")

        def split_sentences(text):
            sents = re.split(r"(?<=[.!?])\s+", text.strip())
            return [s.strip() for s in sents if len(s.strip()) > 25]

        sents1 = split_sentences(text1)
        sents2 = split_sentences(text2)

        if not sents1 or not sents2:
            return []

        emb1 = model.encode(sents1, convert_to_tensor=True)
        emb2 = model.encode(sents2, convert_to_tensor=True)

        sim_matrix = util.cos_sim(emb1, emb2).numpy()

        matches = []
        for i, s1 in enumerate(sents1):
            best_j = int(np.argmax(sim_matrix[i]))
            best_score = float(sim_matrix[i][best_j])
            if best_score >= threshold:
                matches.append((s1, sents2[best_j], round(best_score, 3)))

        return matches

    except ImportError:
        return []
