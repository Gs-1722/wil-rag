# scripts/ingest.py
"""
Builds the retrieval index WITHOUT FAISS (Windows-friendly).
- Reads docs from kb/clean/
- Chunks text
- Saves:
    index/meta.json  (chunks + metadata)
    index/doc_embs.npy  (precomputed embeddings; float32, L2-normalized)
Run:
    python scripts/ingest.py
"""

import os, json, re
from pathlib import Path
from typing import List, Dict

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "kb" / "clean"
INDEX_DIR = ROOT / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

EMB_MODEL_NAME = os.getenv("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ----------------- simple loaders -----------------
TEXT_EXTS = {".txt", ".md"}
PDF_EXTS  = {".pdf"}

def load_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def load_pdf(p: Path) -> str:
    # minimal, dependency-free PDF text extraction
    # for better quality use pypdf if you want, but keep it simple for now
    try:
        from pypdf import PdfReader  # optional dependency
        r = PdfReader(str(p))
        return "\n".join(page.extract_text() or "" for page in r.pages)
    except Exception:
        print(f"[warn] Could not parse PDF via pypdf: {p.name}; skipping.")
        return ""

def read_doc(p: Path) -> str:
    if p.suffix.lower() in TEXT_EXTS:
        return load_text(p)
    if p.suffix.lower() in PDF_EXTS:
        return load_pdf(p)
    return ""

# ----------------- chunking -----------------
def clean_text(s: str) -> str:
    s = s.replace("\r", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def chunk_text(s: str, max_tokens: int = 500, overlap: int = 80) -> List[str]:
    """
    Token-agnostic simple chunker by sentence-ish boundaries.
    Good enough for MiniLM models.
    """
    s = clean_text(s)
    if not s:
        return []
    # split on paragraphs
    paras = [p.strip() for p in s.split("\n\n") if p.strip()]
    chunks, buf = [], []
    count = 0
    for para in paras:
        tokens = para.split()
        if count + len(tokens) <= max_tokens:
            buf.append(para)
            count += len(tokens)
        else:
            if buf:
                chunks.append("\n\n".join(buf))
            # start new with overlap from previous tail
            tail = " ".join(tokens[:overlap]) if overlap > 0 else ""
            buf = [tail, para] if tail else [para]
            count = len(" ".join(buf).split())
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks

# ----------------- crawl KB and build meta -----------------
def build_corpus() -> List[Dict]:
    files = []
    for p in KB_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in (TEXT_EXTS | PDF_EXTS):
            files.append(p)
    files.sort()
    print(f"[ingest] found {len(files)} source files")
    corpus = []
    for doc_id, p in enumerate(files):
        text = read_doc(p)
        if not text:
            continue
        chs = chunk_text(text)
        title = p.stem
        for sec_id, ch in enumerate(chs):
            corpus.append({
                "doc_id": doc_id,
                "title": title,
                "section": f"chunk_{sec_id}",
                "path": str(p.relative_to(ROOT)),
                "text": ch
            })
    print(f"[ingest] total chunks: {len(corpus)}")
    return corpus

def write_index(corpus: List[Dict]):
    # meta.json (chunks + minimal meta)
    meta = {
        "chunks": [c["text"] for c in corpus],
        "meta": [
            {k: c[k] for k in ("doc_id", "title", "section", "path")}
            for c in corpus
        ]
    }
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ingest] wrote {INDEX_DIR/'meta.json'}")

def embed_chunks(chunks: List[str]) -> np.ndarray:
    print(f"[ingest] encoding {len(chunks)} chunks with {EMB_MODEL_NAME}")
    model = SentenceTransformer(EMB_MODEL_NAME)
    model.to("cpu")
    model.eval()
    X = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype(np.float32)
    return X

def main():
    if not KB_DIR.exists():
        raise FileNotFoundError(f"Missing KB folder: {KB_DIR} (create it and put .md/.txt/.pdf inside)")

    corpus = build_corpus()
    if not corpus:
        print("[ingest] no chunks to index; exiting.")
        return

    write_index(corpus)

    # save embeddings (so retriever starts instantly)
    chunks = [c["text"] for c in corpus]
    embs = embed_chunks(chunks)
    np.save(INDEX_DIR / "doc_embs.npy", embs)
    print(f"[ingest] wrote embeddings to {INDEX_DIR/'doc_embs.npy'}")

if __name__ == "__main__":
    main()
