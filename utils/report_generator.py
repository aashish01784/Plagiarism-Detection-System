import os
import tempfile
from datetime import datetime


def generate_report(
    documents: dict,
    combined_scores: dict,
    tfidf_scores: dict,
    semantic_scores: dict,
    threshold: float
) -> str:
    """
    Generate a plain-text plagiarism report and save to a temp file.

    Returns:
        Path to the generated report file.
    """
    lines = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append("=" * 65)
    lines.append("        AI PLAGIARISM DETECTION SYSTEM — REPORT")
    lines.append("=" * 65)
    lines.append(f"Generated : {now}")
    lines.append(f"Threshold : {threshold}%")
    lines.append(f"Documents : {len(documents)}")
    lines.append(f"Pairs     : {len(combined_scores)}")
    lines.append("")

    # Summary
    flagged = {k: v for k, v in combined_scores.items() if v * 100 >= threshold}
    lines.append("-" * 65)
    lines.append(f"SUMMARY: {len(flagged)} / {len(combined_scores)} pairs flagged as potential plagiarism")
    lines.append("-" * 65)
    lines.append("")

    # Document list
    lines.append("DOCUMENTS ANALYSED:")
    for i, name in enumerate(documents.keys(), 1):
        word_count = len(documents[name]["raw"].split())
        lines.append(f"  [{i}] {name}  ({word_count:,} words)")
    lines.append("")

    # All scores sorted
    lines.append("-" * 65)
    lines.append("PAIRWISE SIMILARITY SCORES (sorted by combined score):")
    lines.append("-" * 65)

    sorted_pairs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)

    for (doc1, doc2), score in sorted_pairs:
        pct = score * 100
        tfidf_pct = tfidf_scores.get((doc1, doc2), score) * 100
        sem_pct = semantic_scores.get((doc1, doc2), score) * 100 if semantic_scores else None

        flag = "⚠ FLAGGED" if pct >= threshold else "  OK"
        risk = "HIGH" if pct >= 70 else ("MEDIUM" if pct >= threshold else "LOW")

        lines.append(f"\n  {flag}  [{risk} RISK]")
        lines.append(f"  Document A : {doc1}")
        lines.append(f"  Document B : {doc2}")
        lines.append(f"  TF-IDF     : {tfidf_pct:.2f}%")
        if sem_pct is not None:
            lines.append(f"  Semantic   : {sem_pct:.2f}%")
        lines.append(f"  Combined   : {pct:.2f}%")

    lines.append("")
    lines.append("-" * 65)
    lines.append("FLAGGED PAIRS DETAIL:")
    lines.append("-" * 65)

    if flagged:
        for (doc1, doc2), score in sorted(flagged.items(), key=lambda x: x[1], reverse=True):
            pct = score * 100
            lines.append(f"\n  ⚠ {doc1}  ↔  {doc2}")
            lines.append(f"    Combined Similarity: {pct:.2f}%")
            lines.append(f"    Recommendation: Manual review required.")
    else:
        lines.append("\n  No pairs exceeded the threshold. No plagiarism detected.")

    lines.append("")
    lines.append("=" * 65)
    lines.append("END OF REPORT")
    lines.append("=" * 65)

    report_text = "\n".join(lines)

    # Write to temp file
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    )
    tmp.write(report_text)
    tmp.close()

    return tmp.name
