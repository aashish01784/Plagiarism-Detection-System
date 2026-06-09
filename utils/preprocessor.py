import re
import string


# Simple built-in stopwords (no nltk dependency required)
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "it", "its", "be", "was", "are",
    "were", "has", "have", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "not", "no", "nor",
    "so", "yet", "both", "either", "neither", "each", "every", "all",
    "any", "few", "more", "most", "other", "some", "such", "than", "too",
    "very", "just", "because", "as", "until", "while", "although", "if",
    "then", "that", "this", "these", "those", "i", "me", "my", "we", "our",
    "you", "your", "he", "she", "his", "her", "they", "their", "what",
    "which", "who", "whom", "when", "where", "why", "how", "about", "above",
    "after", "again", "against", "between", "into", "through", "during",
    "before", "also", "here", "there", "up", "down", "out", "off", "over",
    "under", "further", "once", "only", "own", "same", "s", "t", "re"
}


def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline:
    1. Lowercase
    2. Remove punctuation & special characters
    3. Remove extra whitespace
    4. Remove stopwords
    """
    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove punctuation & special chars
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove digits (optional — keep if you want number-based matching)
    text = re.sub(r"\d+", " ", text)

    # Tokenize
    tokens = text.split()

    # Remove stopwords and short tokens
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]

    return " ".join(tokens)


def get_sentences(text: str) -> list:
    """Split raw text into sentences for sentence-level analysis."""
    # Split on sentence-ending punctuation
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    # Filter out very short fragments
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences
