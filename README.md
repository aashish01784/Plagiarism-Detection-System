# 🔍 AI Plagiarism Detection System

A powerful, AI-powered plagiarism detector built with **Streamlit**, **TF-IDF**, and **Sentence-BERT**. Upload `.txt` or `.pdf` files and instantly detect exact copies, paraphrased content, and semantic similarities.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Feature | Description |
|---|---|
| 📄 Multi-file Upload | Upload multiple `.txt` or `.pdf` files at once |
| 🔤 Smart Preprocessing | Lowercase, punctuation removal, stopword removal |
| 📊 TF-IDF Analysis | Keyword-based cosine similarity with bigram support |
| 🧠 Semantic SBERT | Sentence-BERT for paraphrase detection |
| ⚖️ Hybrid Scoring | Weighted combination of TF-IDF + Semantic scores |
| 🔦 Sentence Highlighting | Visually marks matched sentences in both documents |
| 📋 Report Export | Download a full `.txt` plagiarism report |
| ⚙️ Configurable | Adjust threshold, model weights via sidebar |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-plagiarism-detector.git
cd ai-plagiarism-detector
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On first run, the Sentence-BERT model (`all-MiniLM-L6-v2`, ~80MB) will be downloaded automatically.

### 4. Run the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
ai-plagiarism-detector/
│
├── app.py                        # Main Streamlit application
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── utils/
│   ├── __init__.py
│   ├── text_extractor.py         # PDF & TXT text extraction
│   ├── preprocessor.py           # Text cleaning & tokenization
│   ├── tfidf_similarity.py       # TF-IDF cosine similarity
│   ├── semantic_similarity.py    # Sentence-BERT embeddings
│   ├── highlighter.py            # Sentence-level highlight matching
│   └── report_generator.py       # TXT report export
│
└── sample_docs/
    ├── document1.txt             # Sample: AI/ML topic
    ├── document2.txt             # Sample: Paraphrased version of doc1
    └── document3.txt             # Sample: Different topic (Climate)
```

---

## 🧠 How It Works

```
Upload Files
     │
     ▼
Extract Text (pdfplumber / plain text)
     │
     ▼
Preprocess (lowercase → remove punct → remove stopwords)
     │
     ├──► TF-IDF Vectorization → Cosine Similarity
     │
     └──► Sentence-BERT Embeddings → Cosine Similarity
                    │
                    ▼
          Weighted Combined Score
                    │
                    ▼
    Plagiarism % + Sentence Highlights + Report
```

---

## ⚙️ Configuration

Adjust these settings in the **sidebar**:

| Setting | Default | Description |
|---|---|---|
| Plagiarism Threshold | 40% | Flag pairs above this score |
| Enable SBERT | ✅ On | Toggle semantic analysis |
| TF-IDF Weight | 0.4 | Weight for keyword similarity |
| Semantic Weight | 0.6 | Weight for semantic similarity |

---

## 📦 Dependencies

```
streamlit>=1.32.0
scikit-learn>=1.3.0
numpy>=1.24.0
sentence-transformers>=2.7.0
pdfplumber>=0.10.0
PyPDF2>=3.0.0
```

---

## 🧪 Testing with Sample Docs

Use the provided sample documents to test:
- `document1.txt` + `document2.txt` → **High similarity** (paraphrased content)
- `document1.txt` + `document3.txt` → **Low similarity** (different topics)

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙋 FAQ

**Q: Does it work offline?**  
A: TF-IDF works fully offline. SBERT downloads the model (~80MB) on first run, then works offline.

**Q: How many files can I upload?**  
A: No hard limit — but performance may slow with 10+ large documents due to SBERT encoding.

**Q: Can it detect AI-generated text?**  
A: It compares documents against each other. For AI-detection against a reference corpus, additional tools are needed.
