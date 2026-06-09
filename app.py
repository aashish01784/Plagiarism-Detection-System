import streamlit as st
import os
import tempfile
from pathlib import Path

from utils.text_extractor import extract_text_from_file
from utils.preprocessor import preprocess_text
from utils.tfidf_similarity import compute_tfidf_similarity
from utils.semantic_similarity import compute_semantic_similarity
from utils.report_generator import generate_report
from utils.highlighter import highlight_similar_sentences

st.set_page_config(
    page_title="AI Plagiarism Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    text-align: center;
    color: white;
}

.main-header h1 {
    font-size: 2.4rem;
    font-weight: 700;
    letter-spacing: -0.5px;
    margin-bottom: 0.4rem;
}

.main-header p {
    color: #a9b4d6;
    font-size: 1rem;
    font-weight: 300;
}

.score-card {
    background: white;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    border-left: 5px solid #302b63;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    margin-bottom: 1rem;
}

.score-high { border-left-color: #e53e3e !important; }
.score-medium { border-left-color: #dd6b20 !important; }
.score-low { border-left-color: #38a169 !important; }

.metric-box {
    background: #f8f9ff;
    border: 1px solid #e0e4f0;
    border-radius: 10px;
    padding: 1.2rem;
    text-align: center;
}

.metric-box .value {
    font-size: 2rem;
    font-weight: 700;
    color: #302b63;
    font-family: 'JetBrains Mono', monospace;
}

.metric-box .label {
    font-size: 0.8rem;
    color: #718096;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 0.3rem;
}

.highlight-original {
    background-color: #fed7d7;
    border-radius: 3px;
    padding: 1px 3px;
}

.highlight-match {
    background-color: #c6f6d5;
    border-radius: 3px;
    padding: 1px 3px;
}

.section-title {
    font-size: 1.2rem;
    font-weight: 600;
    color: #1a202c;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 0.5rem;
    margin-bottom: 1.2rem;
}

.badge-high { background: #fed7d7; color: #c53030; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }
.badge-medium { background: #feebc8; color: #c05621; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }
.badge-low { background: #c6f6d5; color: #276749; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# --- Header ---
st.markdown("""
<div class="main-header">
    <h1>🔍 AI Plagiarism Detection System</h1>
    <p>Upload documents and detect plagiarism using TF-IDF + Sentence-BERT semantic analysis</p>
</div>
""", unsafe_allow_html=True)


# --- Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ Detection Settings")

    threshold = st.slider(
        "Plagiarism Threshold (%)",
        min_value=10, max_value=90, value=40, step=5,
        help="Pairs above this are flagged as plagiarized"
    )

    use_semantic = st.checkbox(
        "Enable Semantic Analysis (SBERT)",
        value=True,
        help="Uses Sentence-BERT for deep paraphrase detection. Slower but more accurate."
    )

    weight_tfidf = st.slider("TF-IDF Weight", 0.0, 1.0, 0.4, 0.1)
    weight_semantic = round(1.0 - weight_tfidf, 1)
    st.info(f"Semantic Weight: **{weight_semantic}**")

    st.markdown("---")
    st.markdown("### 📋 About")
    st.markdown("""
    - **TF-IDF**: Keyword-based similarity
    - **SBERT**: Paraphrase-aware semantic similarity
    - **Combined**: Weighted hybrid score
    """)


# --- File Upload ---
st.markdown('<div class="section-title">📁 Upload Documents</div>', unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    "Upload TXT or PDF files (minimum 2 required)",
    type=["txt", "pdf"],
    accept_multiple_files=True,
    help="Upload at least 2 documents to compare"
)

if uploaded_files and len(uploaded_files) >= 2:
    st.success(f"✅ {len(uploaded_files)} files uploaded successfully")

    # Save files to temp dir
    temp_dir = tempfile.mkdtemp()
    file_paths = []
    doc_names = []

    for uploaded_file in uploaded_files:
        path = os.path.join(temp_dir, uploaded_file.name)
        with open(path, "wb") as f:
            f.write(uploaded_file.read())
        file_paths.append(path)
        doc_names.append(uploaded_file.name)

    # Preview uploads
    with st.expander("👁️ Preview Uploaded Files"):
        cols = st.columns(min(len(file_paths), 3))
        for i, (path, name) in enumerate(zip(file_paths, doc_names)):
            with cols[i % 3]:
                text = extract_text_from_file(path)
                st.markdown(f"**{name}**")
                st.text_area("", text[:500] + ("..." if len(text) > 500 else ""), height=120, key=f"prev_{i}")

    # Run Analysis
    if st.button("🚀 Run Plagiarism Analysis", type="primary", use_container_width=True):

        with st.spinner("Extracting and preprocessing text..."):
            documents = {}
            for path, name in zip(file_paths, doc_names):
                raw = extract_text_from_file(path)
                documents[name] = {
                    "raw": raw,
                    "processed": preprocess_text(raw)
                }

        with st.spinner("Computing TF-IDF similarity..."):
            tfidf_scores = compute_tfidf_similarity(documents)

        semantic_scores = {}
        if use_semantic:
            with st.spinner("Loading Sentence-BERT model and computing semantic similarity (may take 30s first run)..."):
                try:
                    semantic_scores = compute_semantic_similarity(documents)
                except Exception as e:
                    st.warning(f"⚠️ Semantic model unavailable: {e}. Using TF-IDF only.")
                    use_semantic = False

        # Combine scores
        combined_scores = {}
        pairs = list(tfidf_scores.keys())
        for pair in pairs:
            t = tfidf_scores.get(pair, 0)
            s = semantic_scores.get(pair, t)
            if use_semantic and semantic_scores:
                combined_scores[pair] = round(weight_tfidf * t + weight_semantic * s, 2)
            else:
                combined_scores[pair] = t

        st.session_state["results"] = {
            "documents": documents,
            "tfidf_scores": tfidf_scores,
            "semantic_scores": semantic_scores,
            "combined_scores": combined_scores,
            "threshold": threshold,
            "use_semantic": use_semantic
        }


# --- Results ---
if "results" in st.session_state:
    res = st.session_state["results"]
    combined = res["combined_scores"]
    docs = res["documents"]
    thresh = res["threshold"]

    st.markdown("---")
    st.markdown('<div class="section-title">📊 Results Overview</div>', unsafe_allow_html=True)

    flagged = {k: v for k, v in combined.items() if v * 100 >= thresh}
    max_score = max(combined.values()) * 100 if combined else 0
    avg_score = (sum(combined.values()) / len(combined) * 100) if combined else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-box"><div class="value">{len(docs)}</div><div class="label">Documents</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-box"><div class="value">{len(combined)}</div><div class="label">Pairs Checked</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-box"><div class="value">{len(flagged)}</div><div class="label">Flagged Pairs</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-box"><div class="value">{max_score:.1f}%</div><div class="label">Highest Similarity</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-title">📋 Similarity Scores — All Pairs</div>', unsafe_allow_html=True)

    sorted_pairs = sorted(combined.items(), key=lambda x: x[1], reverse=True)

    for (doc1, doc2), score in sorted_pairs:
        pct = score * 100
        if pct >= 70:
            card_cls, badge_cls, badge_txt = "score-high", "badge-high", "HIGH RISK"
        elif pct >= thresh:
            card_cls, badge_cls, badge_txt = "score-medium", "badge-medium", "MEDIUM RISK"
        else:
            card_cls, badge_cls, badge_txt = "score-low", "badge-low", "LOW RISK"

        tfidf_pct = res["tfidf_scores"].get((doc1, doc2), score) * 100
        sem_pct = res["semantic_scores"].get((doc1, doc2), score) * 100 if res["use_semantic"] else None

        sem_html = f"&nbsp;|&nbsp; Semantic: <b>{sem_pct:.1f}%</b>" if sem_pct is not None else ""

        st.markdown(f"""
        <div class="score-card {card_cls}">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <b>{doc1}</b> &nbsp;↔&nbsp; <b>{doc2}</b><br>
                    <small style="color:#718096;">TF-IDF: <b>{tfidf_pct:.1f}%</b>{sem_html}&nbsp;|&nbsp; Combined: <b>{pct:.1f}%</b></small>
                </div>
                <div style="text-align:right;">
                    <span class="{badge_cls}">{badge_txt}</span><br>
                    <span style="font-size:1.6rem; font-weight:700; font-family:'JetBrains Mono',monospace; color:#302b63;">{pct:.1f}%</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Highlighted Content
    if flagged:
        st.markdown("---")
        st.markdown('<div class="section-title">🔦 Highlighted Similarities</div>', unsafe_allow_html=True)

        top_pair = max(flagged.items(), key=lambda x: x[1])
        doc1_name, doc2_name = top_pair[0]

        with st.expander(f"View matched sentences: {doc1_name} ↔ {doc2_name}", expanded=True):
            highlighted = highlight_similar_sentences(
                docs[doc1_name]["raw"],
                docs[doc2_name]["raw"]
            )
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**{doc1_name}**")
                st.markdown(highlighted["doc1_html"], unsafe_allow_html=True)
            with col2:
                st.markdown(f"**{doc2_name}**")
                st.markdown(highlighted["doc2_html"], unsafe_allow_html=True)
            st.caption("🔴 Red = matched sentences &nbsp;|&nbsp; White = unique content")

    # Report
    st.markdown("---")
    st.markdown('<div class="section-title">📄 Download Report</div>', unsafe_allow_html=True)

    report_path = generate_report(docs, combined, res["tfidf_scores"], res["semantic_scores"], thresh)
    with open(report_path, "r") as f:
        report_content = f.read()

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ Download TXT Report",
            data=report_content,
            file_name="plagiarism_report.txt",
            mime="text/plain",
            use_container_width=True
        )
    with col2:
        with st.expander("👁️ Preview Report"):
            st.text(report_content[:2000])

elif uploaded_files and len(uploaded_files) < 2:
    st.warning("⚠️ Please upload at least **2 documents** to run a comparison.")
else:
    st.info("👆 Upload 2 or more .txt or .pdf files above to get started.")
