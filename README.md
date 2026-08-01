# ॐ VedaAI — RAG Conversational AI for Ancient Indian Scriptures

**VedaAI** is a Retrieval-Augmented Generation (RAG) conversational chatbot built to answer questions on ancient Indian scriptures (Vedas, Upanishads, Bhagavad Gita, Puranas, Ramayana, Mahabharata) using sentence-transformers, FAISS vector search, Google Gemini API, and a local Hugging Face fallback model.

---

## 🌟 Key Features

- **Local Scripture Vector Corpus**: Ingests UTF-8 plain text files (`.txt`) dropped directly into the `corpus/` folder.
- **Smart Chunking**: Automatically detects verse/shloka patterns (e.g., `Verse 2.47`, `1.1.1`, `Shloka 5`) or falls back to length-managed paragraph chunking (~100–500 chars).
- **FAISS Cosine Vector Search**: Fast indexing and retrieval using `sentence-transformers` (`all-MiniLM-L6-v2`) and normalized L2 vectors (`IndexFlatIP`).
- **Grounded Generation via Gemini**: Passes top retrieved scripture passages to Google Gemini (`gemini-2.0-flash`), strictly instructing it to cite source files & verse numbers or state *"I don't have a scripture reference for this"* rather than hallucinating.
- **Rate Limit Retry & Backoff**: Automatic retry logic with exponential backoff for Gemini API rate limits.
- **Local HF Fallback**: Gracefully falls back to a local Hugging Face model if Gemini is unavailable, marking responses as *"generated without full scripture verification"*.
- **Sleek Vedic UI**: Modern dark-mode web application featuring glassmorphism, responsive chat bubbles, index status indicators, and expandable source citation cards.

---

## 📁 Project Structure

```
vedaai/
├── main.py                 # FastAPI backend, RAG pipeline, Gemini call retries & UI server
├── scripture_retriever.py  # Corpus loading, preprocessing, smart chunking, FAISS index & CLI
├── test_retriever.py       # Automated unit test suite verifying vector indexing & retrieval
├── corpus/                 # Directory to drop scripture .txt files (e.g. RigVeda.txt, Gita.txt)
├── static/
│   └── index.html          # Vedic dark-mode chat UI with expandable citation cards
├── requirements.txt        # Pinned UTF-8 dependencies
├── .env.example            # Template for environment configuration
├── .env                    # Environment variables (GEMINI_API_KEY)
└── README.md
```

---

## 🚀 Quickstart Guide

### 1. Installation

Install all required Python dependencies:

```bash
pip install -r requirements.txt
```

### 2. Configure Environment (.env)

Create a `.env` file in the root directory (or edit the provided template):

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
GEMINI_MODEL=gemini-2.0-flash
EMBEDDING_MODEL=all-MiniLM-L6-v2
RETRIEVAL_TOP_K=5
RELEVANCE_THRESHOLD=0.25
```

> **Note**: Get a free API key from [Google AI Studio](https://aistudio.google.com/).

---

## 📜 Adding Scripture Text Files (Data Step)

1. Drop your plain text scripture files into the `corpus/` folder:
   - `corpus/BhagavadGita.txt`
   - `corpus/RigVeda.txt`
   - `corpus/Mahabharata.txt`
   - `corpus/Upanishads.txt`
2. Ensure files are **UTF-8 plain text**. Page markers like `--- Page 12 ---` or `[Page 5]` will automatically be stripped during ingestion.

---

## ⚙️ Building / Rebuilding the Index

Run the CLI command to force re-indexing whenever you add or update `.txt` files in `corpus/`:

```bash
python scripture_retriever.py --rebuild
```

You can also test queries directly from the command line:

```bash
python scripture_retriever.py --query "What is duty without attachment?"
```

---

## 🧪 Running Automated Tests

Run the sample test script to verify indexing and retrieval against a small test corpus:

```bash
python test_retriever.py
```

---

## 🌐 Launching the Web App

Start the FastAPI application:

```bash
python main.py
```

Or via uvicorn directly:

```bash
uvicorn main:app --reload --port 8000
```

Open your browser and navigate to **`http://localhost:8000`** to interact with **VedaAI**.
