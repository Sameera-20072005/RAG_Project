"""Question answering over the project's AI.pdf using cosine-similarity RAG."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "AI.pdf"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
MIN_SIMILARITY = 0.25

# Load project-local configuration regardless of the shell's current directory.
load_dotenv(BASE_DIR / ".env")


@dataclass
class TextChunk:
    text: str
    page: int


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks, preferring word boundaries."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def load_pdf_chunks(pdf_path: Path = PDF_PATH) -> List[TextChunk]:
    """Extract text from the configured PDF and retain page numbers."""
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}. Place AI.pdf beside main.py."
        )

    try:
        reader = PdfReader(str(pdf_path))
        chunks: List[TextChunk] = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            for text in split_text(page_text):
                chunks.append(TextChunk(text=text, page=page_number))
    except Exception as exc:
        raise RuntimeError(f"Could not read '{pdf_path.name}': {exc}") from exc

    if not chunks:
        raise ValueError(
            "No selectable text was extracted from AI.pdf. If it is a scanned PDF, "
            "run OCR on it first."
        )
    return chunks


def retrieve_chunks(
    question: str,
    chunks: Sequence[TextChunk],
    embedding_model: SentenceTransformer,
) -> tuple[List[TextChunk], float]:
    """Rank PDF chunks by cosine similarity to the user's question."""
    chunk_vectors = embedding_model.encode(
        [chunk.text for chunk in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    question_vector = embedding_model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )
    scores = cosine_similarity(question_vector, chunk_vectors)[0]
    best_indices = np.argsort(scores)[::-1][: min(TOP_K, len(chunks))]
    return [chunks[int(index)] for index in best_indices], float(scores[best_indices[0]])


def answer_question(question: str, retrieved: Sequence[TextChunk]) -> str:
    """Generate an answer with a LangChain Gemini chain, grounded in retrieved text."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_google_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add your Google AI Studio API key to the .env file."
        )

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()
    context = "\n\n".join(
        f"[PDF page {chunk.page}]\n{chunk.text}" for chunk in retrieved
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the question using only the supplied PDF excerpts. "
                "If the excerpts do not contain the answer, reply exactly: "
                "I could not find that information in the provided PDF. "
                "Do not use outside knowledge. Cite supporting page numbers, "
                "for example [page 3].",
            ),
            ("human", "PDF excerpts:\n{context}\n\nQuestion: {question}"),
        ]
    )
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=api_key)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question}).strip()


def main() -> None:
    print(f"Using PDF: {PDF_PATH.name}")
    question = input("Ask a question about the PDF: ").strip()
    if not question:
        print("Error: question cannot be empty.")
        return
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_google_api_key_here":
        print("Error: add a valid GOOGLE_API_KEY to the .env file beside main.py.")
        return

    try:
        chunks = load_pdf_chunks()
        print(f"Loaded {len(chunks)} text chunks. Preparing embeddings...")
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        retrieved, best_score = retrieve_chunks(question, chunks, embedding_model)

        if best_score < MIN_SIMILARITY:
            answer = "I could not find that information in the provided PDF."
        else:
            answer = answer_question(question, retrieved)

        print(f"\nQuestion: {question}\n")
        print(f"Answer: {answer}\n")
        pages = sorted({chunk.page for chunk in retrieved})
        print("Retrieved PDF pages: " + ", ".join(map(str, pages)))
    except Exception as exc:
        print(f"\nError: {exc}")
        if isinstance(exc, ImportError):
            print("Install project dependencies with: python -m pip install -r requirements.txt")
        elif "API_KEY_INVALID" in str(exc) or "API key not valid" in str(exc):
            print(
                "Google rejected the key. Replace GOOGLE_API_KEY in .env with a valid "
                "Google AI Studio API key, save the file, then restart the app."
            )
        elif "429" in str(exc) or "quota" in str(exc).lower():
            print("The Google API quota may be exhausted; check the API key's project and quota.")
        elif "API key" in str(exc) or "API_KEY" in str(exc):
            print("Check that .env exists beside main.py and contains a valid GOOGLE_API_KEY.")


if __name__ == "__main__":
    main()
