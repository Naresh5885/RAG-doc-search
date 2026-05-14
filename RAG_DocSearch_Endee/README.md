# 📚 RAG Document Search — Powered by Endee Vector Database

> **Internship Project Submission** — A production-style Retrieval Augmented Generation (RAG) system built on top of [Endee](https://github.com/endee-io/endee), a high-performance open-source vector database.

---

## 🧠 Project Overview

This project implements a complete **RAG (Retrieval Augmented Generation)** pipeline for semantic document search:

- Upload any PDF document
- Ask questions in natural language
- The system retrieves the most semantically relevant passages using **Endee as the vector database**
- Results are ranked by cosine similarity score

This is not a keyword search — it understands *meaning*, not just matching words.

---

## 🏗️ System Design

```
┌─────────────────────────────────────────────────────────┐
│                  INDEXING PIPELINE                      │
│                                                         │
│  sample.pdf ──► PDF Extractor ──► Text Chunker          │
│                                        │                │
│                               Sentence Transformer      │
│                               (all-MiniLM-L6-v2)        │
│                                        │                │
│                               384-dim Vectors           │
│                                        │                │
│                               ┌────────▼────────┐       │
│                               │  Endee VectorDB  │       │
│                               │  (HNSW Index)    │       │
│                               └─────────────────┘       │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                   QUERY PIPELINE                        │
│                                                         │
│  User Question ──► Sentence Transformer                 │
│                          │                              │
│                   384-dim Query Vector                  │
│                          │                              │
│                   ┌──────▼──────────┐                   │
│                   │  Endee Query    │  cosine similarity │
│                   │  top_k=3, ef=128│                   │
│                   └──────┬──────────┘                   │
│                          │                              │
│                   Top-K Relevant Chunks                 │
│                          │                              │
│                   Ranked Answer Output                  │
└─────────────────────────────────────────────────────────┘
```

---

## 🔧 Technology Stack

| Component | Technology |
|-----------|-----------|
| Vector Database | **[Endee](https://github.com/endee-io/endee)** (HNSW, cosine, INT8) |
| Embeddings | Sentence Transformers `all-MiniLM-L6-v2` (384-dim) |
| PDF Parsing | `pdfplumber` |
| Language | Python 3.10+ |
| Deployment | Docker (Endee server) |

---

## ⚙️ How Endee is Used

This project uses Endee as the **core vector storage and retrieval engine**:

1. **Index Creation** — A cosine-similarity HNSW index with 384 dimensions and INT8 precision
2. **Vector Upsert** — Each text chunk is embedded and stored with metadata
3. **Semantic Query** — Question embedding is queried against the index with configurable `ef` for recall tuning
4. **Filtered Search** — `chunk_index` filter field enables targeted retrieval

```python
from endee import Endee, Precision

client = Endee()
client.set_base_url("http://localhost:8080/api/v1")

index = client.create_index(
    name="rag_pdf_index",
    dimension=384,
    space_type="cosine",
    precision=Precision.INT8,
)

index.upsert([{"id": "chunk_0", "vector": [...], "meta": {"text": "..."}}])

results = index.query(vector=[...], top_k=3, ef=128)
```

---

## 🚀 Setup & Run

### Prerequisites
- Python 3.10+
- Docker Desktop ([download](https://docs.docker.com/get-docker/))

---

### Step 1 — Clone This Repository

```bash
git clone https://github.com/YOUR_USERNAME/RAG_DocSearch_Endee.git
cd RAG_DocSearch_Endee
```

---

### Step 2 — Star & Fork Endee (Required)

Before running:
1. ⭐ **Star** the Endee repo: [https://github.com/endee-io/endee](https://github.com/endee-io/endee)
2. 🍴 **Fork** it to your GitHub account

---

### Step 3 — Start the Endee Vector Database

```bash
docker compose up -d
```

Verify it's running by opening: [http://localhost:8080](http://localhost:8080)

---

### Step 4 — Python Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate

pip install -r requirements.txt
```

> ⚠️ First install downloads the AI model (~90 MB) — takes 2–3 min

---

### Step 5 — Add Your PDF

Place your PDF file in the project root folder and rename it:

```
sample.pdf
```

---

### Step 6 — Run the RAG System

```bash
python rag_search.py
```

---

## 💬 Example Output

```
================================================================
  RAG DOCUMENT SEARCH  —  Powered by Endee Vector Database
================================================================

🔗  Connecting to Endee at http://localhost:8080 …
    ✔  Connected

🤖  Loading embedding model: all-MiniLM-L6-v2 …
    ✔  Model ready

[1/5] 📄 Reading PDF: sample.pdf
      ✔  Extracted 14,320 characters

[2/5] ✂️  Chunking text  (size=500, overlap=50)
      ✔  30 chunks created

[3/5] 🗃️  Setting up Endee Vector Index: 'rag_pdf_index'
      ✔  Index created  (dim=384, metric=cosine, precision=INT8)

[4/5] 🔢  Embedding 30 chunks → Endee
      ✔  All 30 vectors stored in Endee

================================================================
  ASK ANYTHING ABOUT YOUR PDF  (type 'exit' to quit)
================================================================

🔍  Your Question: What is antenna bandwidth?

════════════════════════════════════════════════════════════════
  ❓ QUESTION: What is antenna bandwidth?
════════════════════════════════════════════════════════════════

  📌 Result #1  |  Similarity: 0.9231  |  ID: chunk_4
  ────────────────────────────────────────────────────────────
  The bandwidth of an antenna refers to the range of
  frequencies over which the antenna can operate...

  📌 Result #2  |  Similarity: 0.8741  |  ID: chunk_7
  ...
```

---

## 📁 Project Structure

```
RAG_DocSearch_Endee/
├── rag_search.py          ← Main RAG pipeline
├── requirements.txt       ← Python dependencies
├── docker-compose.yml     ← Endee server setup
├── sample.pdf             ← Your document (add this)
└── README.md              ← This file
```

---

## 🔬 Key Concepts

| Term | Explanation |
|------|-------------|
| **RAG** | Retrieve relevant chunks from a knowledge base, then use them to answer questions |
| **Vector Embedding** | Text converted to a 384-dimensional numeric vector capturing semantic meaning |
| **HNSW** | Hierarchical Navigable Small World graph — Endee's fast approximate nearest-neighbour algorithm |
| **Cosine Similarity** | Measures angle between vectors; score of 1.0 = identical meaning |
| **Chunking** | Splitting large text into overlapping windows to preserve context at boundaries |
| **INT8 Precision** | 8-bit quantization of vectors — reduces memory 4× with minimal quality loss |

---

## 🤝 Acknowledgements

- [Endee](https://github.com/endee-io/endee) — open-source high-performance vector database
- [Sentence Transformers](https://www.sbert.net/) — semantic embedding models
- [PDFPlumber](https://github.com/jsvine/pdfplumber) — PDF text extraction
