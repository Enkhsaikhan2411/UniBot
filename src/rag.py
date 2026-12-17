
import json
import os
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# -----------------------------
# CONFIGURATION
# -----------------------------

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

DOCUMENTS_PATH = "data/documents.json"
CHUNKS_PATH = "data/chunks.json"
INDEX_PATH = "models/faiss.index"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 3

# Embedding model cache
_embedding_model = None


# -----------------------------
# LOAD MODEL
# -----------------------------

def get_embedding_model():
    global _embedding_model

    if _embedding_model is None:
        print("Loading embedding model...")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    return _embedding_model


# -----------------------------
# LOAD DOCUMENTS
# -----------------------------

def load_documents():
    with open(
        DOCUMENTS_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


# -----------------------------
# CREATE CHUNKS
# -----------------------------

def create_chunks(documents):
    chunks = []

    for doc in documents:
        content = doc["content"]
        start = 0
        chunk_number = 0

        while start < len(content):
            end = start + CHUNK_SIZE

            text = content[start:end].strip()

            if text:
                chunks.append({
                    "id": doc["id"],
                    "title": doc["title"],
                    "source": doc["source"],
                    "date": doc["date"],
                    "url": doc["url"],
                    "chunk_number": chunk_number,
                    "start_position": start,
                    "content": text
                })

                chunk_number += 1

            if end >= len(content):
                break

            start = end - CHUNK_OVERLAP

    return chunks


# -----------------------------
# BUILD FAISS INDEX
# -----------------------------

def build_rag():

    print("Loading documents...")
    documents = load_documents()

    print("Creating chunks...")
    chunks = create_chunks(documents)

    if not chunks:
        raise ValueError("No document chunks were created.")

    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    with open(
        CHUNKS_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    embedding_model = get_embedding_model()

    texts = [
        chunk["title"] + " " + chunk["content"]
        for chunk in chunks
    ]

    print("Creating embeddings...")

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    print("Building FAISS index...")

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    faiss.write_index(
        index,
        INDEX_PATH
    )

    print("\nRAG system created successfully!")
    print("Documents:", len(documents))
    print("Chunks:", len(chunks))
    print("Embedding dimension:", embeddings.shape[1])


# -----------------------------
# SEARCH DOCUMENTS
# -----------------------------

def search_documents(question, top_k=TOP_K):

    embedding_model = get_embedding_model()

    index = faiss.read_index(INDEX_PATH)

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        chunks = json.load(file)

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        result = chunks[idx].copy()
        result["score"] = float(score)

        results.append(result)

    return results


# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":

    build_rag()

    print("\nTesting search...")

    question = "Оюутны кредит дүйцүүлэхэд ямар төлбөр төлөх вэ?"

    results = search_documents(question)

    for i, result in enumerate(results, 1):

        print(f"\n--- Result {i} ---")
        print("Title:", result["title"])
        print("Chunk:", result["chunk_number"])
        print("Position:", result["start_position"])
        print("Score:", round(result["score"], 3))
        print("Content:", result["content"])
        print("Source:", result["source"])
        print("URL:", result["url"])
