
import re

from rank_bm25 import BM25Okapi

from rag.ingestion import build_chunks
from rag.retrieval import build_vector_index, semantic_search


# RRF constant
RRF_K = 60


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def build_bm25_index(chunks):
    """Build a BM25 keyword-search index."""

    tokenized_chunks = [
        tokenize(chunk["text"]) for chunk in chunks
    ]

    return BM25Okapi(tokenized_chunks)


def keyword_search(query, bm25_index, chunks, top_k=5):
    """Retrieve relevant chunks using BM25 keyword matching."""

    query_tokens = tokenize(query)

    scores = bm25_index.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices[:top_k]:

        chunk = chunks[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": float(scores[index]),
            "title": chunk["metadata"]["title"],
            "source_name": chunk["metadata"]["source_name"],
            "source_url": chunk["metadata"]["source_url"]
        })

    return results


def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    k=RRF_K,
    top_k=5
):
    """Combine semantic and keyword rankings using RRF."""

    fused_scores = {}
    chunk_lookup = {}

    retrieval_lists = [
        semantic_results,
        keyword_results
    ]

    for result_list in retrieval_lists:

        for rank, result in enumerate(result_list, start=1):

            chunk_id = result["chunk_id"]

            rrf_score = 1 / (k + rank)

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0) + rrf_score
            )

            chunk_lookup[chunk_id] = result

    ranked_chunks = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    final_results = []

    for chunk_id, score in ranked_chunks[:top_k]:

        result = chunk_lookup[chunk_id].copy()

        result["rrf_score"] = score

        final_results.append(result)

    return final_results


def hybrid_search(
    query,
    vector_index,
    bm25_index,
    chunks,
    top_k=5
):
    """Perform semantic search, keyword search and RRF fusion."""

    semantic_results = semantic_search(
        query,
        vector_index,
        chunks,
        top_k=top_k
    )

    keyword_results = keyword_search(
        query,
        bm25_index,
        chunks,
        top_k=top_k
    )

    final_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=top_k
    )

    return final_results


if __name__ == "__main__":

    print("Building retrieval indexes...")

    chunks = build_chunks()

    vector_index, chunks = build_vector_index()

    bm25_index = build_bm25_index(chunks)

    print("\nFAISS and BM25 indexes are ready.")

    test_queries = [
        "How is recall calculated?",
        "Why is human oversight important in credit risk modelling?",
        "What is the purpose of a credit risk model?"
    ]

    for query in test_queries:

        print("\n" + "=" * 65)
        print("QUERY:", query)
        print("=" * 65)

        results = hybrid_search(
            query,
            vector_index,
            bm25_index,
            chunks,
            top_k=3
        )

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print(f"Document: {result['title']}")
            print(f"RRF Score: {result['rrf_score']:.5f}")
            print(f"Source: {result['source_name']}")
            print(f"URL: {result['source_url']}")
            print(f"Text: {result['text'][:300]}...")
