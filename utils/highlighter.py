import re
from difflib import SequenceMatcher


def highlight_similar_sentences(text1: str, text2: str, threshold: float = 0.55) -> dict:
    """
    Highlight sentences in both documents that are similar to each other.

    Returns:
        dict with 'doc1_html' and 'doc2_html' — HTML strings with highlights
    """
    sents1 = _split_sentences(text1)
    sents2 = _split_sentences(text2)

    matched_idx1 = set()
    matched_idx2 = set()

    for i, s1 in enumerate(sents1):
        for j, s2 in enumerate(sents2):
            score = _sentence_similarity(s1, s2)
            if score >= threshold:
                matched_idx1.add(i)
                matched_idx2.add(j)

    doc1_html = _build_html(sents1, matched_idx1)
    doc2_html = _build_html(sents2, matched_idx2)

    return {"doc1_html": doc1_html, "doc2_html": doc2_html}


def _split_sentences(text: str) -> list:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sents if len(s.strip()) > 15]


def _sentence_similarity(s1: str, s2: str) -> float:
    """Fast token-based similarity using SequenceMatcher."""
    s1_lower = s1.lower()
    s2_lower = s2.lower()
    return SequenceMatcher(None, s1_lower, s2_lower).ratio()


def _build_html(sentences: list, matched_indices: set) -> str:
    parts = []
    for i, sent in enumerate(sentences):
        if i in matched_indices:
            parts.append(
                f'<mark style="background:#fed7d7; border-radius:3px; padding:2px 4px;">{sent}</mark>'
            )
        else:
            parts.append(f'<span>{sent}</span>')

    content = " ".join(parts)
    return f"""
    <div style="
        background: #f8f9ff;
        border: 1px solid #e0e4f0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        line-height: 1.8;
        font-size: 0.92rem;
        max-height: 350px;
        overflow-y: auto;
    ">
        {content}
    </div>
    """
