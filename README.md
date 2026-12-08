# PDF RAG Question Answering

This project answers questions using the PDF file `AI.pdf` in the project folder. It does not ask the user for a PDF path; only the question is entered at runtime.

## Pipeline

1. `pypdf` extracts text from each page of `AI.pdf`.
2. Extracted text is divided into overlapping chunks, with the source page number retained.
3. Sentence Transformers creates embeddings for the chunks and question.
4. Scikit-learn cosine similarity ranks chunks and selects the top matches.
5. A LangChain prompt sends the retrieved PDF excerpts and question to Gemini.
6. The program prints the question, answer, and retrieved page numbers. The prompt directs Gemini to answer only from the excerpts; a low-similarity question gets an immediate “not found” answer.

## Setup

Use Python 3.10 or later. From this project folder, install the packages:

```powershell
python -m pip install -r requirements.txt
```

Open `.env` and replace `your_google_api_key_here` with a Google AI Studio API key. Keep the key private. The `.env` file is excluded from Git; `.env.example` is a template.

Ensure `AI.pdf` remains beside `main.py`, then start the app:

```powershell
python main.py
```

Enter a question when prompted. The first run downloads the embedding model, which requires an internet connection.

## Troubleshooting

- **`ModuleNotFoundError`**: Activate the intended Python environment and run `python -m pip install -r requirements.txt` with that same Python executable.
- **Missing/invalid Google API key**: Check `.env` is beside `main.py`, and that `GOOGLE_API_KEY` contains a valid key without surrounding quotes.
- **API quota or 429 error**: Check the API key's Google project and Gemini API quota/billing settings.
- **No extractable text**: `pypdf` reads selectable PDF text. Scanned/image-only PDFs need OCR before this program can use them.
- **PDF not found**: The expected path is the `AI.pdf` file beside `main.py`.
- **Model not found/permission error**: Verify that the model in `GEMINI_MODEL` is enabled for the Google API key's project.

## Configuration

The default Gemini model is configured in `.env` with `GEMINI_MODEL`. Chunk size (1000 characters), overlap (200 characters), top-k (4), similarity threshold (0.25), and embedding model are set near the top of `main.py`.
