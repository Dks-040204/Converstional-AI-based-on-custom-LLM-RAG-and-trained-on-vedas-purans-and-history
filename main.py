import os
import re
import time
import asyncio
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

import google.generativeai as genai
from scripture_retriever import ScriptureRetriever

# Load environment variables (.env with fallback to .env.example)
load_dotenv(".env")
load_dotenv(".env.example")

def get_gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

app = FastAPI(
    title="VedaAI Chatbot API",
    description="RAG-based AI assistant for ancient Indian scriptures using Google Gemini and FAISS retrieval.",
    version="1.0.0"
)

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ScriptureRetriever
retriever = ScriptureRetriever()
retriever.load_or_build_index()

# Lazily loaded local HF fallback model
hf_fallback_pipeline = None

def get_hf_fallback():
    global hf_fallback_pipeline
    if hf_fallback_pipeline is None:
        try:
            print("[VedaAI] Initializing local Hugging Face fallback model (distilgpt2)...")
            from transformers import pipeline
            hf_fallback_pipeline = pipeline("text-generation", model="distilgpt2", max_new_tokens=100)
        except Exception as e:
            print(f"[VedaAI] Failed to load local HF fallback model: {e}")
            hf_fallback_pipeline = False
    return hf_fallback_pipeline

class ChatRequest(BaseModel):
    message: str
    top_k: Optional[int] = 5
    threshold: Optional[float] = 0.25

class SourceItem(BaseModel):
    source: str
    verse: Optional[str] = None
    text: str
    score: float

class ChatResponse(BaseModel):
    response: str
    sources: List[SourceItem]
    model_used: str

@app.get("/api/status")
def get_status():
    """Returns status of corpus files and FAISS index."""
    corpus_files = []
    if os.path.exists(retriever.corpus_dir):
        corpus_files = [f for f in os.listdir(retriever.corpus_dir) if f.endswith('.txt')]
    
    indexed_count = retriever.index.ntotal if (retriever.index is not None) else 0
    api_key = get_gemini_api_key()
    has_api_key = bool(api_key and not api_key.startswith("your_"))
    
    return {
        "status": "ready" if indexed_count > 0 else "needs_indexing",
        "corpus_files_count": len(corpus_files),
        "corpus_files": corpus_files,
        "indexed_passages": indexed_count,
        "has_gemini_api_key": has_api_key,
        "model": DEFAULT_GEMINI_MODEL
    }

def construct_rag_prompt(user_query: str, retrieved_passages: List[Dict[str, Any]]) -> str:
    """Builds structured prompt instructing Gemini to ground response in scripture passages."""
    if not retrieved_passages:
        return (
            f"User Question: '{user_query}'\n\n"
            "CONTEXT:\nNo relevant scripture passages were found in the local database.\n\n"
            "INSTRUCTIONS:\n"
            "State clearly and politely: 'I don't have a scripture reference for this in my corpus.' "
            "Do NOT invent or fabricate any citations, verses, or quotes."
        )

    context_str = ""
    for i, p in enumerate(retrieved_passages, 1):
        verse_str = f" ({p['verse']})" if p.get('verse') else ""
        context_str += f"[{i}] Source: {p['source']}{verse_str}\nPassage Text: {p['text']}\n\n"

    prompt = (
        f"You are VedaAI, a respectful and scholarly AI assistant specializing in ancient Indian scriptures "
        f"(Vedas, Upanishads, Bhagavad Gita, Puranas, Ramayana, Mahabharata).\n\n"
        f"CONTEXT PASSAGES FROM SCRIPTURE DATABASE:\n{context_str}\n"
        f"USER QUESTION: {user_query}\n\n"
        f"CRITICAL INSTRUCTIONS:\n"
        f"1. Answer the user's question using ONLY the provided context passages whenever possible.\n"
        f"2. Explicitly cite the source text name (e.g. BhagavadGita.txt) and verse/section number for every claim made.\n"
        f"3. If the context does not contain enough information to answer the question, state: 'I don't have a scripture reference for this.' "
        f"Do NOT invent quotes, verse numbers, or citations.\n"
        f"4. Keep the tone wisdom-focused, clear, dignified, and insightful."
    )
    return prompt

def call_gemini_with_retry(prompt: str, max_retries: int = 3) -> str:
    """Calls Gemini API with exponential backoff / retry delay parsing on rate limits."""
    api_key = get_gemini_api_key()
    if not api_key or api_key.startswith("your_"):
        raise ValueError("Missing or unconfigured GEMINI_API_KEY in .env file.")

    genai.configure(api_key=api_key)
    
    # Model fallback list if primary model is unavailable
    models_to_try = [DEFAULT_GEMINI_MODEL, "gemini-3.6-flash", "gemini-flash-latest", "gemini-3.1-flash-lite", "gemini-2.0-flash"]
    
    last_error = None
    for model_name in models_to_try:
        try:
            model = genai.GenerativeModel(model_name)
            for attempt in range(max_retries):
                try:
                    response = model.generate_content(prompt)
                    if response and response.text:
                        return response.text
                except Exception as err:
                    err_msg = str(err)
                    last_error = err
                    print(f"[VedaAI Gemini Error] Model {model_name}, Attempt {attempt+1}/{max_retries}: {err_msg}")
                    
                    # Parse retry delay if specified by API response
                    match = re.search(r'retry[^\d]*(\d+)', err_msg, re.IGNORECASE)
                    if match:
                        sleep_time = int(match.group(1)) + 1
                    else:
                        sleep_time = (2 ** attempt) + 1
                    
                    if attempt < max_retries - 1:
                        time.sleep(sleep_time)
        except Exception as outer_err:
            last_error = outer_err
            continue

    raise last_error or RuntimeError("Gemini API call failed after retries.")

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    user_query = request.message.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query message cannot be empty.")

    # Step 1: Check corpus and index state
    if retriever.index is None or retriever.index.ntotal == 0:
        corpus_files = [f for f in os.listdir(retriever.corpus_dir) if f.endswith('.txt')] if os.path.exists(retriever.corpus_dir) else []
        if not corpus_files:
            return ChatResponse(
                response="Please add scripture text files (.txt) to the `corpus/` folder and run `python scripture_retriever.py --rebuild` to build the vector index.",
                sources=[],
                model_used="system-notice"
            )
        else:
            return ChatResponse(
                response="Scripture files were found in `corpus/`, but the FAISS vector index is not yet built. Please run `python scripture_retriever.py --rebuild` in your terminal to index the texts.",
                sources=[],
                model_used="system-notice"
            )

    # Step 2: Retrieve top passages
    passages = retriever.retrieve(
        query=user_query,
        top_k=request.top_k or 5,
        min_score_threshold=request.threshold or 0.25
    )

    formatted_sources = [
        SourceItem(
            source=p["source"],
            verse=p.get("verse"),
            text=p["text"],
            score=p["score"]
        )
        for p in passages
    ]

    # Step 3: Prompt generation
    prompt = construct_rag_prompt(user_query, passages)

    # Step 4: Call Gemini Generator with retry
    try:
        gemini_response = call_gemini_with_retry(prompt)
        return ChatResponse(
            response=gemini_response,
            sources=formatted_sources,
            model_used=DEFAULT_GEMINI_MODEL
        )
    except Exception as e:
        print(f"[VedaAI] Gemini API unavailable/failed ({e}). Attempting local HF fallback...")
        
        # Step 5: Fallback to local HF model
        hf = get_hf_fallback()
        if hf:
            try:
                fallback_prompt = f"Question: {user_query}\nAnswer:"
                res = hf(fallback_prompt, max_new_tokens=80, do_sample=True, top_p=0.9, pad_token_id=50256)
                gen_text = res[0]['generated_text'].replace(fallback_prompt, "").strip()
                
                fallback_annotated = (
                    f"{gen_text}\n\n"
                    f"*[Note: generated without full scripture verification as Gemini API was unavailable]*"
                )
                return ChatResponse(
                    response=fallback_annotated,
                    sources=formatted_sources,
                    model_used="fallback-local-hf"
                )
            except Exception as hf_err:
                print(f"[VedaAI] Local HF fallback execution error: {hf_err}")

        # If both Gemini and HF fail/unconfigured
        err_message = (
            f"Unable to connect to Gemini API. Error: {str(e)}.\n"
            f"Please verify your `GEMINI_API_KEY` in `.env`."
        )
        return ChatResponse(
            response=err_message,
            sources=formatted_sources,
            model_used="error-fallback"
        )

# Serve static frontend files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    """Serves the main HTML chat interface."""
    index_file = os.path.join("static", "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return JSONResponse({"message": "VedaAI API is running. static/index.html not found."})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
