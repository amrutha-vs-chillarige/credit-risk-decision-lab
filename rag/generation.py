import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from rag.retrieval import build_vector_index
from rag.hybrid_retrieval import build_bm25_index, hybrid_search


# --------------------------------------------------
# Load Gemini API key
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your project-root .env file."
    )


# --------------------------------------------------
# Gemini configuration
# --------------------------------------------------

MODEL_NAME = "gemini-3.5-flash-lite"

client = genai.Client(api_key=API_KEY)


# --------------------------------------------------
# Generate an answer using retrieved evidence
# --------------------------------------------------

def generate_answer(question, retrieved_chunks):
    """
    Generate an answer grounded in chunks returned by hybrid retrieval.
    """

    if not retrieved_chunks:
        return (
            "I couldn't find relevant evidence in the knowledge base "
            "to answer that."
        )

    evidence = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        evidence.append(
            f"[{i}] Document: {chunk['title']}\n"
            f"Source: {chunk['source_name']}\n"
            f"URL: {chunk['source_url']}\n"
            f"Content: {chunk['text']}"
        )

    context = "\n\n".join(evidence)

    prompt = f"""
You are a credit-risk analysis assistant.

Answer the user's question using only the evidence provided below.
If the evidence does not contain enough information, say so clearly.
Do not invent facts or make a credit decision.
Cite supporting evidence using its bracketed number, such as [1] or [2].

EVIDENCE:
{context}

USER QUESTION:
{question}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


# --------------------------------------------------
# Test the complete retrieval + generation pipeline
# --------------------------------------------------

if __name__ == "__main__":

    print("Building retrieval indexes...")

    vector_index, chunks = build_vector_index()
    bm25_index = build_bm25_index(chunks)

    print("\nFAISS and BM25 indexes are ready.")

    question = "Why is human oversight important in credit risk modelling?"

    print("\nRetrieving relevant evidence...")

    retrieved_chunks = hybrid_search(
        question,
        vector_index,
        bm25_index,
        chunks,
        top_k=3
    )

    print("\nRetrieved sources:")

    for i, chunk in enumerate(retrieved_chunks, start=1):
        print(f"\n[{i}] {chunk['title']}")
        print(f"Source: {chunk['source_name']}")
        print(f"URL: {chunk['source_url']}")

    print("\nGenerating answer with Gemini...")

    answer = generate_answer(question, retrieved_chunks)

    print("\n========== RAG ANSWER ==========\n")
    print(answer)
