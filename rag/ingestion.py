
from pathlib import Path
from hashlib import sha256
from typing import Any
import re


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"

DEFAULT_CHUNK_SIZE = 180
DEFAULT_CHUNK_OVERLAP = 40


# Metadata for our curated documents.
SOURCE_METADATA = {
    "credit_risk_fundamentals.md": {
        "source_name": "Basel Committee on Banking Supervision",
        "source_url": "https://www.bis.org/publ/bcbs75.htm",
        "source_type": "reference_summary",
    },
    "classification_metrics.md": {
        "source_name": "Scikit-learn Documentation",
        "source_url": "https://scikit-learn.org/stable/modules/model_evaluation.html",
        "source_type": "reference_summary",
    },
    "model_evaluation.md": {
        "source_name": "Scikit-learn Documentation",
        "source_url": "https://scikit-learn.org/stable/modules/model_evaluation.html",
        "source_type": "reference_summary",
    },
    "responsible_ai.md": {
        "source_name": "NIST AI Risk Management Framework",
        "source_url": "https://www.nist.gov/itl/ai-risk-management-framework",
        "source_type": "reference_summary",
    },
    "project_methodology.md": {
        "source_name": "Credit Risk Decision Lab",
        "source_url": "https://github.com/amrutha-vs-chillarige/credit-risk-decision-lab",
        "source_type": "project_documentation",
    },
}


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text: str) -> str:
    """
    Normalise whitespace while preserving paragraph structure.
    """

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove trailing whitespace from individual lines.
    lines = [line.strip() for line in text.split("\n")]

    text = "\n".join(lines)

    return text.strip()


# --------------------------------------------------
# DOCUMENT LOADING
# --------------------------------------------------

def load_documents(
    directory: Path = KNOWLEDGE_BASE_DIR,
) -> list[dict[str, Any]]:
    """
    Load Markdown documents and attach source metadata.
    """

    if not directory.exists():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {directory}"
        )

    documents = []

    markdown_files = sorted(directory.rglob("*.md"))

    if not markdown_files:
        raise ValueError(
            f"No Markdown documents found in {directory}"
        )

    for file_path in markdown_files:

        raw_text = file_path.read_text(
            encoding="utf-8"
        )

        content = clean_text(raw_text)

        if not content:
            continue

        # Extract the first Markdown heading.
        heading = re.search(
            r"^#\s+(.+)$",
            content,
            re.MULTILINE,
        )

        title = (
            heading.group(1).strip()
            if heading
            else file_path.stem.replace("_", " ").title()
        )

        filename = file_path.name

        source_info = SOURCE_METADATA.get(
            filename,
            {
                "source_name": "Unknown source",
                "source_url": "",
                "source_type": "uncategorised",
            },
        )

        relative_path = file_path.relative_to(
            directory
        ).as_posix()

        # Stable document identifier.
        document_id = sha256(
            f"{relative_path}:{content}".encode("utf-8")
        ).hexdigest()[:16]

        documents.append({
            "document_id": document_id,
            "title": title,
            "content": content,
            "file_name": filename,
            "source_name": source_info["source_name"],
            "source_url": source_info["source_url"],
            "source_type": source_info["source_type"],
        })

    if not documents:
        raise ValueError(
            "No non-empty documents were loaded."
        )

    return documents


# --------------------------------------------------
# DOCUMENT CHUNKING
# --------------------------------------------------

def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping word-based chunks.

    chunk_size: Maximum number of words per chunk.
    overlap: Number of words shared between consecutive chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller "
            "than chunk_size."
        )

    words = text.split()

    if not words:
        return []

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words),
        )

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks


# --------------------------------------------------
# BUILD COMPLETE KNOWLEDGE BASE
# --------------------------------------------------

def build_chunks(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Load documents, split them into chunks
    and preserve source metadata.
    """

    documents = load_documents()

    all_chunks = []

    for document in documents:

        text_chunks = chunk_text(
            document["content"],
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for index, chunk in enumerate(text_chunks):

            # Stable chunk identifier.
            chunk_id = sha256(
                (
                    f"{document['document_id']}:"
                    f"{index}:{chunk}"
                ).encode("utf-8")
            ).hexdigest()[:16]

            all_chunks.append({
                "chunk_id": chunk_id,
                "document_id": document["document_id"],
                "chunk_index": index,
                "text": chunk,
                "metadata": {
                    "title": document["title"],
                    "file_name": document["file_name"],
                    "source_name": document["source_name"],
                    "source_url": document["source_url"],
                    "source_type": document["source_type"],
                    "word_count": len(chunk.split()),
                },
            })

    return all_chunks


# --------------------------------------------------
# LOCAL TESTING
# --------------------------------------------------

if __name__ == "__main__":

    documents = load_documents()

    chunks = build_chunks()

    print("\n========== KNOWLEDGE BASE REPORT ==========")

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks generated: {len(chunks)}")

    print("\n========== DOCUMENTS ==========")

    for document in documents:
        print(
            f"- {document['title']} "
            f"({document['source_name']})"
        )

    print("\n========== SAMPLE CHUNK ==========")

    if chunks:
        sample = chunks[0]

        print("Chunk ID:", sample["chunk_id"])
        print("Document:", sample["metadata"]["title"])
        print("Source:", sample["metadata"]["source_name"])
        print("Word count:", sample["metadata"]["word_count"])
        print("\nText preview:\n")
        print(sample["text"][:500])

    print("\nKnowledge base ingestion completed.")
