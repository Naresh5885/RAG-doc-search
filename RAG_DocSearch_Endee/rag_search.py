"""
RAG Document Search System
===========================
Vector DB  : Endee (https://github.com/endee-io/endee)
Embeddings : sentence-transformers (all-MiniLM-L6-v2, 384-dim)
Pipeline   : PDF → Chunks → Endee Index → Semantic Search → RAG Answer
"""

import os
import sys
import time
import pdfplumber
from sentence_transformers import SentenceTransformer
from endee import Endee, Precision


# ─────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────
ENDEE_HOST      = os.getenv("ENDEE_HOST", "http://localhost:8080")
ENDEE_TOKEN     = os.getenv("ENDEE_TOKEN", "")        # leave blank if no auth
INDEX_NAME      = "rag_pdf_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_DIM      = 384
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 50
TOP_K           = 3


# ─────────────────────────────────────────────────────────
# STEP 1 — PDF EXTRACTION
# ─────────────────────────────────────────────────────────
def extract_text(pdf_path: str) -> str:
    print(f"\n[1/5] 📄 Reading PDF: {pdf_path}")
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    print(f"      ✔  Extracted {len(text):,} characters")
    return text


# ─────────────────────────────────────────────────────────
# STEP 2 — TEXT CHUNKING  (overlapping windows)
# ─────────────────────────────────────────────────────────
def chunk_text(text: str) -> list[str]:
    print(f"\n[2/5] ✂️  Chunking text  (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    chunks, start = [], 0
    while start < len(text):
        end   = min(start + CHUNK_SIZE, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    print(f"      ✔  {len(chunks)} chunks created")
    return chunks


# ─────────────────────────────────────────────────────────
# STEP 3 — ENDEE VECTOR INDEX
# ─────────────────────────────────────────────────────────
def setup_endee_index(client: Endee) -> object:
    print(f"\n[3/5] 🗃️  Setting up Endee Vector Index: '{INDEX_NAME}'")

    # Drop stale index if exists
    try:
        idx = client.get_index(name=INDEX_NAME)
        idx.delete()
        print("      ↻  Deleted existing index (fresh load)")
    except Exception:
        pass

    index = client.create_index(
        name       = INDEX_NAME,
        dimension  = VECTOR_DIM,
        space_type = "cosine",
        precision  = Precision.INT8,
    )
    print(f"      ✔  Index created  (dim={VECTOR_DIM}, metric=cosine, precision=INT8)")
    return index


# ─────────────────────────────────────────────────────────
# STEP 4 — EMBED & UPSERT (batches of 100)
# ─────────────────────────────────────────────────────────
def embed_and_store(index, chunks: list[str], model: SentenceTransformer):
    print(f"\n[4/5] 🔢  Embedding {len(chunks)} chunks → Endee")

    batch_size = 100                                    # Endee max = 1 000
    total = 0

    for b_start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[b_start : b_start + batch_size]

        vectors = model.encode(batch_chunks, show_progress_bar=False).tolist()

        records = [
            {
                "id"    : f"chunk_{b_start + i}",
                "vector": vectors[i],
                "meta"  : {"text": batch_chunks[i][:200]},   # preview in meta
                "filter": {"chunk_index": b_start + i},
            }
            for i in range(len(batch_chunks))
        ]

        index.upsert(records)
        total += len(records)
        print(f"      ↑  Upserted {total}/{len(chunks)} vectors …", end="\r")

    print(f"\n      ✔  All {total} vectors stored in Endee")

    # Small pause — let HNSW index settle
    time.sleep(0.5)


# ─────────────────────────────────────────────────────────
# STEP 5 — RETRIEVE  (semantic search via Endee)
# ─────────────────────────────────────────────────────────
def retrieve(index, query: str, model: SentenceTransformer) -> list[dict]:
    q_vec = model.encode([query])[0].tolist()

    results = index.query(
        vector         = q_vec,
        top_k          = TOP_K,
        ef             = 128,
        include_vectors= False,
    )
    return results                                       # list of {id, similarity, meta}


# ─────────────────────────────────────────────────────────
# DISPLAY ANSWER
# ─────────────────────────────────────────────────────────
def show_answer(query: str, results: list, chunks: list[str]):
    # Recover full chunk text from in-memory list using chunk id
    id_to_chunk = {f"chunk_{i}": chunks[i] for i in range(len(chunks))}

    print("\n" + "═" * 64)
    print(f"  ❓ QUESTION: {query}")
    print("═" * 64)

    for rank, item in enumerate(results, 1):
        chunk_id   = item["id"]
        similarity = item.get("similarity", 0)
        full_text  = id_to_chunk.get(chunk_id, item.get("meta", {}).get("text", ""))

        print(f"\n  📌 Result #{rank}  |  Similarity: {similarity:.4f}  |  ID: {chunk_id}")
        print("  " + "─" * 60)
        # Wrap text at 60 chars per line
        words, line = full_text.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > 60:
                print(f"  {line}")
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            print(f"  {line}")

    print("\n" + "═" * 64)


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────
def main():
    print("=" * 64)
    print("  RAG DOCUMENT SEARCH  —  Powered by Endee Vector Database")
    print("=" * 64)

    pdf_path = "sample.pdf"
    if not os.path.exists(pdf_path):
        print(f"\n❌  '{pdf_path}' not found.")
        print("    Place your PDF in the project root and rename it sample.pdf")
        sys.exit(1)

    # Connect to Endee
    print(f"\n🔗  Connecting to Endee at {ENDEE_HOST} …")
    client = Endee(ENDEE_TOKEN) if ENDEE_TOKEN else Endee()
    client.set_base_url(f"{ENDEE_HOST}/api/v1")
    print("    ✔  Connected")

    # Load embedding model
    print(f"\n🤖  Loading embedding model: {EMBEDDING_MODEL} …")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("    ✔  Model ready")

    # RAG pipeline
    raw_text = extract_text(pdf_path)
    chunks   = chunk_text(raw_text)
    index    = setup_endee_index(client)
    embed_and_store(index, chunks, model)

    # Interactive Q&A
    print("\n" + "=" * 64)
    print("  ASK ANYTHING ABOUT YOUR PDF  (type 'exit' to quit)")
    print("=" * 64)

    while True:
        try:
            query = input("\n🔍  Your Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if query.lower() in ("exit", "quit", "q", ""):
            print("\n👋  Goodbye!")
            break

        results = retrieve(index, query, model)
        show_answer(query, results, chunks)


if __name__ == "__main__":
    main()
