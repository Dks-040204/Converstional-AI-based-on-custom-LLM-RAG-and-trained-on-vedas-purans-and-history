import os
import re
import pickle
import argparse
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

try:
    import faiss
    from sentence_transformers import SentenceTransformer
except ImportError:
    faiss = None
    SentenceTransformer = None

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CORPUS_DIR = "corpus"
DEFAULT_INDEX_PATH = "faiss_index.idx"
DEFAULT_METADATA_PATH = "data.pkl"

class ScriptureRetriever:
    def __init__(
        self,
        corpus_dir: str = DEFAULT_CORPUS_DIR,
        index_path: str = DEFAULT_INDEX_PATH,
        metadata_path: str = DEFAULT_METADATA_PATH,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        min_chunk_len: int = 100,
        max_chunk_len: int = 500
    ):
        self.corpus_dir = corpus_dir
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.model_name = model_name
        self.min_chunk_len = min_chunk_len
        self.max_chunk_len = max_chunk_len
        
        self.model = None
        self.index = None
        self.metadata: List[Dict[str, Any]] = []

    def load_model(self):
        """Lazy load embedding model."""
        if self.model is None:
            if SentenceTransformer is None:
                raise ImportError("sentence-transformers is required. Install via requirements.txt")
            print(f"[ScriptureRetriever] Loading embedding model '{self.model_name}'...")
            self.model = SentenceTransformer(self.model_name)

    def preprocess_text(self, text: str) -> str:
        """Strip page markers and normalize whitespace."""
        # Strip page markers such as "--- Page 12 ---", "[Page 5]", "-- PAGE 1 --"
        text = re.sub(r'---\s*(?:Page|PAGE)\s*\d+\s*---', '', text)
        text = re.sub(r'\[\s*(?:Page|PAGE)\s*\d+\s*\]', '', text)
        
        # Normalize carriage returns and excessive empty lines
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        # Collapse multiple spaces on the same line
        lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in text.split('\n')]
        return '\n'.join(lines)

    def chunk_text(self, text: str, source_filename: str) -> List[Dict[str, Any]]:
        """
        Intelligently chunk text by detecting verse/shloka numbers, or fall back to
        paragraph-based chunking with min ~100 chars and max ~500 chars.
        """
        cleaned_text = self.preprocess_text(text)
        if not cleaned_text.strip():
            return []

        chunks = []

        # Check for numbered verses/shlokas pattern:
        # Patterns like: "1.1.1", "Verse 12", "Shloka 5", "BG 2.47", "Chapter 1, Verse 2", "1.2:"
        verse_pattern = re.compile(
            r'(?:^|\n)\s*((?:(?:Verse|Shloka|Section|Chapter\s+\d+,?\s*Verse|BG)\s*)?\d+(?:\.\d+)+|\bVerse\s+\d+|\bShloka\s+\d+)'
            r'[:\.\s\-]+',
            re.IGNORECASE
        )

        matches = list(verse_pattern.finditer(cleaned_text))
        
        if len(matches) >= 2:
            # Verse pattern detected! Split text by verse markers
            for i in range(len(matches)):
                start_idx = matches[i].start()
                end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned_text)
                
                verse_label = matches[i].group(1).strip()
                chunk_str = cleaned_text[start_idx:end_idx].strip()
                
                # Collapse internal whitespace for passage text
                clean_chunk = re.sub(r'\s+', ' ', chunk_str)
                if len(clean_chunk) >= 20:  # ignore tiny empty markers
                    chunks.append({
                        "source": source_filename,
                        "verse": verse_label,
                        "text": clean_chunk
                    })
            if chunks:
                return chunks

        # Fallback: Paragraph-based chunking with length control
        paragraphs = [p.strip() for p in cleaned_text.split('\n\n') if p.strip()]
        
        current_chunk = ""
        paragraph_counter = 1

        for para in paragraphs:
            para_clean = re.sub(r'\s+', ' ', para)
            
            # If paragraph itself is too large (> max_chunk_len), split by sentences
            if len(para_clean) > self.max_chunk_len:
                if current_chunk:
                    chunks.append({
                        "source": source_filename,
                        "verse": f"Section {paragraph_counter}",
                        "text": current_chunk.strip()
                    })
                    current_chunk = ""
                    paragraph_counter += 1
                
                # Sentence split
                sentences = re.split(r'(?<=[.!?])\s+', para_clean)
                sub_chunk = ""
                for sentence in sentences:
                    if len(sub_chunk) + len(sentence) + 1 <= self.max_chunk_len:
                        sub_chunk = (sub_chunk + " " + sentence).strip()
                    else:
                        if len(sub_chunk) >= self.min_chunk_len:
                            chunks.append({
                                "source": source_filename,
                                "verse": f"Section {paragraph_counter}",
                                "text": sub_chunk
                            })
                            paragraph_counter += 1
                            sub_chunk = sentence
                        else:
                            sub_chunk = (sub_chunk + " " + sentence).strip()
                if sub_chunk:
                    chunks.append({
                        "source": source_filename,
                        "verse": f"Section {paragraph_counter}",
                        "text": sub_chunk
                    })
                    paragraph_counter += 1
            else:
                # Combine small paragraphs up to max_chunk_len
                if len(current_chunk) + len(para_clean) + 1 <= self.max_chunk_len:
                    current_chunk = (current_chunk + " " + para_clean).strip()
                else:
                    if len(current_chunk) >= self.min_chunk_len:
                        chunks.append({
                            "source": source_filename,
                            "verse": f"Section {paragraph_counter}",
                            "text": current_chunk
                        })
                        paragraph_counter += 1
                        current_chunk = para_clean
                    else:
                        current_chunk = (current_chunk + " " + para_clean).strip()

        if current_chunk:
            chunks.append({
                "source": source_filename,
                "verse": f"Section {paragraph_counter}",
                "text": current_chunk
            })

        return chunks

    def build_index(self, force_rebuild: bool = False) -> int:
        """Scans corpus_dir for .txt files, chunks them, computes embeddings, and builds FAISS index."""
        if not os.path.exists(self.corpus_dir):
            os.makedirs(self.corpus_dir, exist_ok=True)
            print(f"[ScriptureRetriever] Created empty corpus directory at '{self.corpus_dir}'.")

        txt_files = [f for f in os.listdir(self.corpus_dir) if f.endswith('.txt')]
        if not txt_files:
            print(f"[ScriptureRetriever] No .txt files found in '{self.corpus_dir}'. Indexing skipped.")
            self.metadata = []
            self.index = None
            return 0

        all_chunks = []
        for filename in sorted(txt_files):
            file_path = os.path.join(self.corpus_dir, filename)
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                file_chunks = self.chunk_text(content, filename)
                all_chunks.extend(file_chunks)
                print(f"[ScriptureRetriever] Processed '{filename}': {len(file_chunks)} chunks created.")
            except Exception as e:
                print(f"[ScriptureRetriever] Error reading file '{filename}': {e}")

        if not all_chunks:
            print("[ScriptureRetriever] No readable text content extracted from corpus.")
            self.metadata = []
            self.index = None
            return 0

        self.load_model()
        texts = [chunk["text"] for chunk in all_chunks]
        print(f"[ScriptureRetriever] Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        # L2 normalize embeddings for Cosine Similarity in IndexFlatIP
        faiss.normalize_L2(embeddings)
        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings.astype('float32'))

        self.index = index
        self.metadata = all_chunks

        # Persist index and metadata
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)

        print(f"[ScriptureRetriever] Index successfully built and saved ({index.ntotal} items stored in '{self.index_path}').")
        return index.ntotal

    def load_or_build_index(self, force_rebuild: bool = False):
        """Loads FAISS index and metadata from disk if available, otherwise builds index."""
        if not force_rebuild and os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                print(f"[ScriptureRetriever] Loading existing index from '{self.index_path}'...")
                self.index = faiss.read_index(self.index_path)
                with open(self.metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
                print(f"[ScriptureRetriever] Loaded index with {self.index.ntotal} passages.")
                return
            except Exception as e:
                print(f"[ScriptureRetriever] Error loading index files ({e}). Rebuilding...")

        self.build_index(force_rebuild=True)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score_threshold: float = 0.25
    ) -> List[Dict[str, Any]]:
        """
        Retrieves top_k relevant scripture passages above min_score_threshold.
        Returns list of dicts with source, verse, text, and similarity score.
        """
        if self.index is None or self.index.ntotal == 0 or not self.metadata:
            self.load_or_build_index()

        if self.index is None or self.index.ntotal == 0 or not self.metadata:
            return []

        self.load_model()
        
        q_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q_emb.astype('float32'), k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            similarity_score = float(score)
            if similarity_score >= min_score_threshold:
                meta = self.metadata[idx].copy()
                meta["score"] = round(similarity_score, 4)
                results.append(meta)

        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VedaAI Scripture Retriever CLI")
    parser.add_argument("--rebuild", action="store_true", help="Force re-indexing of files in corpus/")
    parser.add_argument("--query", type=str, help="Run a test query against the index")
    args = parser.parse_args()

    retriever = ScriptureRetriever()
    if args.rebuild:
        print("[ScriptureRetriever CLI] Rebuilding FAISS index from corpus...")
        retriever.build_index(force_rebuild=True)
    else:
        retriever.load_or_build_index()

    if args.query:
        print(f"\n[ScriptureRetriever CLI] Query: '{args.query}'")
        res = retriever.retrieve(args.query, top_k=3)
        if not res:
            print("No matching scripture passages found above relevance threshold.")
        else:
            for r in res:
                print(f"- [{r['source']} | {r.get('verse', 'N/A')}] (Score: {r['score']})\n  Text: {r['text']}\n")
