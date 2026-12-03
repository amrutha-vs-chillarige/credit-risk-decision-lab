
from functools import lru_cache

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rag.ingestion import build_chunks


# Embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_embedding_model():
    """Load the embedding model once and reuse it."""
    return SentenceTransformer(MODEL_NAME)


def build_vector_index():
    """Convert knowledge-base chunks into embeddings and index them."""

    chunks = build_chunks()

    if not chunks:
        raise ValueError("No chunks found in the knowledge base.")

    model = load_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    # Inner product on normalized vectors = cosine similarity
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print(f"FAISS index created with {index.ntotal} chunks.")

    return index, chunks


def semantic_search(query, index, chunks, top_k=3):
    """Retrieve the most semantically relevant chunks."""

    model = load_embedding_model()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(query_embedding, dtype="float32")

    scores, indices = index.search(query_embedding, min(top_k, len(chunks)))

    results = []

    for score, chunk_index in zip(scores[0], indices[0]):

        if chunk_index == -1:
            continue

        chunk = chunks[int(chunk_index)]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": float(score),
            "title": chunk["metadata"]["title"],
            "source_name": chunk["metadata"]["source_name"],
            "source_url": chunk["metadata"]["source_url"]
        })

    return results


if __name__ == "__main__":

    vector_index, knowledge_chunks = build_vector_index()

    test_queries = [
        "How is recall calculated?",
        "Why is human oversight important in credit risk modelling?",
        "What is the purpose of a credit risk model?"
    ]

    for query in test_queries:

        print("\n" + "=" * 65)
        print("QUERY:", query)
        print("=" * 65)

        results = semantic_search(
            query,
            vector_index,
            knowledge_chunks,
            top_k=3
        )

        for result in results:
            print(f"\nDocument: {result['title']}")
            print(f"Similarity: {result['score']:.4f}")
            print(f"Source: {result['source_name']}")
            print(f"URL: {result['source_url']}")
            print(f"Text: {result['text'][:300]}...")
