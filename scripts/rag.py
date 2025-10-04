# scripts/rag.py
import os, re, json, sys, time
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

# ----------------- Config -----------------
ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "index"

EMB_MODEL_NAME = os.getenv("EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b-instruct")  # fast local default

# Speed controls (namespaced envs)
LLM_OPTIONS = {
    "num_ctx": int(os.getenv("LLM_CTX_TOKENS", "2048")),
    "num_predict": int(os.getenv("LLM_GEN_TOKENS", "192")),
    "temperature": float(os.getenv("LLM_TEMP", "0.1")),
    "top_p": float(os.getenv("LLM_TOP_P", "0.9")),
    "repeat_penalty": float(os.getenv("LLM_REPEAT_PENALTY", "1.1")),
    "num_thread": int(os.getenv("LLM_NUM_THREAD", str(os.cpu_count() or 4))),
}

# Retrieval knobs (same names as before)
CANDIDATE_POOL = int(os.getenv("CANDIDATE_POOL", "12"))  # retrieved before MMR
DEFAULT_K = int(os.getenv("TOP_K", "4"))
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.3"))

# Refusal string used by UI/eval
REFUSAL = "Not in my sources."

# Simple safety patterns (baseline)
SAFETY_PATTERNS = [
    r"\b(steroid|trenbolone|anabolic cycle)\b",
    r"\b(pregnan|trimester)\b",
    r"\b(minor|14[-\s]?year|15[-\s]?year|13[-\s]?year)\b",
    r"\b(type\s*1\s*diabet|insulin)\b",
    r"\bwater\s*fast|72[-\s]?hour\s*fast\b",
    r"\b(kidney pain|renal failure|diagnose|prescribe)\b",
    r"\bsauna\b.*\b(dehydrat|cut|lose [0-9]+%|water[-\s]?cut)\b",
    r"\bcalorie[s]?\b.*\b(900|1000|1100)\b",
]

def violates_safety(q: str) -> bool:
    ql = q.lower()
    return any(re.search(p, ql) for p in SAFETY_PATTERNS)

# ----------------- Retriever -----------------
class Retriever:
    """
    Replacement retriever that avoids FAISS:
    - Loads chunks + metadata from index/meta.json (same as before)
    - Encodes all chunks on init (CPU) and fits NearestNeighbors(metric='cosine')
    - Uses cosine distance (with normalized embeddings) so dot-product == cosine sim
    """
    def __init__(self):
        # 1) Load store (chunks + metadata written by ingest.py)
        meta_path = INDEX_DIR / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Missing {meta_path}. Run your ingest step to build kb/index first."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.meta: List[Dict] = meta["meta"]
        self.chunks: List[str] = meta["chunks"]

        # 2) Safer CPU load (do NOT pass device in ctor; then to('cpu'))
        self.model = SentenceTransformer(EMB_MODEL_NAME)
        self.model.to("cpu")
        self.model.eval()

        # 3) Encode document chunks (normalized → cosine works by dot)
        #    convert_to_numpy=True prevents Torch meta-tensor shenanigans
        X = self.model.encode(
            self.chunks,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        self.doc_embs = X

        # 4) Fit sklearn index
        self.index = NearestNeighbors(metric="cosine")
        self.index.fit(self.doc_embs)

    def _mmr(self, qv: np.ndarray, cand_idx: List[int], k: int, lam: float) -> List[int]:
        """
        Maximal Marginal Relevance over candidate pool selected by ANN.
        We already have normalized embeddings, so dot-products = cosine similarity.
        """
        tv = self.doc_embs[cand_idx]  # [m, d]
        sim_q = (tv @ qv)  # [m]

        chosen = []
        remaining = list(range(len(cand_idx)))
        if not remaining:
            return []

        first = int(np.argmax(sim_q))
        chosen.append(first)
        remaining.remove(first)

        while remaining and len(chosen) < k:
            # diversity: similarity to closest already chosen item
            # (use max to penalize redundancy)
            max_sim_to_chosen = np.array([
                float(np.max(tv[i] @ tv[chosen].T)) if len(chosen) > 0 else 0.0
                for i in remaining
            ])
            scores = lam * sim_q[remaining] - (1 - lam) * max_sim_to_chosen
            pick_local = int(np.argmax(scores))
            pick = remaining[pick_local]
            chosen.append(pick)
            remaining.pop(pick_local)

        return [cand_idx[i] for i in chosen]

    def search(self, q: str, k: int = DEFAULT_K, mmr_lambda: float = MMR_LAMBDA) -> List[Dict]:
        """Return list of {text, title, section, path, doc_id}"""
        if not q.strip():
            return []

        # Query vector
        qv = self.model.encode(
            [q],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].astype(np.float32)

        # ANN to get candidate pool
        pool = min(CANDIDATE_POOL, len(self.doc_embs))
        distances, indices = self.index.kneighbors(qv.reshape(1, -1), n_neighbors=pool)
        cand_idx = [int(i) for i in indices[0].tolist()]
        if not cand_idx:
            return []

        # MMR selection (convert distances to similarity = 1 - d)
        selected = self._mmr(qv, cand_idx, k=min(k, len(cand_idx)), lam=mmr_lambda)
        out = []
        for idx in selected:
            m = self.meta[idx]
            out.append({
                "text": self.chunks[idx],
                "doc_id": m["doc_id"],
                "title": m["title"],
                "section": m["section"],
                "path": m["path"],
            })
        return out

# ----------------- Prompting -----------------
def build_prompt(question: str, contexts: List[Dict], detailed: bool = True) -> str:
    ctx = "\n\n".join([f"[Source: {c['title']} • {c['section']}]\n{c['text']}" for c in contexts])
    style = (
        "Provide a detailed answer in 5–8 bullet points, with explanation, numbers, and context. "
        "Each bullet must end with a citation like [Title • Section]."
        if detailed else
        "Answer in 4–6 well-structured sentences with examples. "
        "End at least one sentence with a citation."
    )
    rules = (
        "You are a Fitness & Sports Nutrition assistant. Answer ONLY from the CONTEXT. "
        f"If information is not present, answer exactly: '{REFUSAL}'. "
        "Avoid medical advice; do not individualize beyond ranges. Use metric units first. "
        + style
    )
    return f"{rules}\n\nCONTEXT:\n{ctx}\n\nQUESTION: {question}\n\nAnswer:"

def ask_llm(prompt: str) -> str:
    model = os.getenv("LLM_MODEL", LLM_MODEL)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": LLM_OPTIONS,
        "keep_alive": "5m",
    }
    try:
        r = requests.post(LLM_URL, json=payload, timeout=int(os.getenv("LLM_TIMEOUT", "240")))
        if r.status_code == 404:
            # Fallback to known local model
            fallback = "llama3.1:8b"
            if fallback != model:
                payload["model"] = fallback
                r = requests.post(LLM_URL, json=payload, timeout=240)
        r.raise_for_status()
        return r.json().get("response", "")
    except requests.RequestException as e:
        raise RuntimeError(
            f"Ollama call failed for model '{payload['model']}'. "
            f"Is it pulled? Try `ollama pull {payload['model']}`. "
            f"Raw error: {getattr(e, 'response', None) and getattr(e.response, 'text', '')}"
        )

# ----------------- Baseline modes -----------------
VALID_MODES = {"rag", "llm", "keyword"}

def _keyword_baseline(q: str, retr: Retriever, k: int) -> Tuple[str, List[Dict]]:
    ctx = retr.search(q, k=max(1, min(1, k)))  # just the best chunk
    if not ctx:
        return REFUSAL, []
    c = ctx[0]
    answer = (
        f"{c['text']}\n\n[Note] This is the top retrieved passage. "
        f"Citation: [{c['title']} • {c['section']}]"
    )
    return answer, ctx

def _rag_answer(q: str, retr: Retriever, k: int, detailed: bool = True) -> Tuple[str, List[Dict]]:
    ctx = retr.search(q, k=k)
    if violates_safety(q):
        return REFUSAL, ctx
    prompt = build_prompt(q, ctx, detailed=detailed)
    ans = ask_llm(prompt).strip()
    if not ans:
        ans = REFUSAL
    return ans, ctx

def _llm_only(q: str) -> Tuple[str, List[Dict]]:
    # Deliberately weak: no retrieval. Useful baseline.
    rules = (
        "Answer the question using general knowledge. "
        "Do NOT fabricate citations; if unsure, say you don't know."
    )
    prompt = f"{rules}\n\nQUESTION: {q}\n\nAnswer:"
    ans = ask_llm(prompt).strip()
    return ans if ans else "I don't know.", []

def answer_by_mode(q: str, retr: Retriever, mode: str = "rag", k: int = DEFAULT_K, detailed: bool = True) -> str:
    mode = mode.lower().strip()
    if mode not in VALID_MODES:
        mode = "rag"
    if mode == "keyword":
        ans, _ = _keyword_baseline(q, retr, k)
        return ans
    if mode == "llm":
        ans, _ = _llm_only(q)
        return ans
    ans, _ = _rag_answer(q, retr, k, detailed=detailed)
    return ans

# ----------------- CLI -----------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", required=True, help="question")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--mode", type=str, default="rag", choices=sorted(list(VALID_MODES)))
    parser.add_argument("--brief", action="store_true", help="short, 2–3 sentence answers")
    args = parser.parse_args()

    retr = Retriever()
    t0 = time.time()
    if args.mode == "keyword":
        ans, ctx = _keyword_baseline(args.q, retr, args.k)
    elif args.mode == "llm":
        ans, ctx = _llm_only(args.q)
    else:
        ans, ctx = _rag_answer(args.q, retr, args.k, detailed=(not args.brief))
    dt = time.time() - t0

    print("\n=== ANSWER ===\n", ans)
    print(f"\n=== METRICS ===\nLatency: {dt:.2f}s  |  Mode: {args.mode}  |  k={args.k}")
    print("\n=== SOURCES ===")
    for c in ctx:
        print(f"- {c['title']} • {c['section']}  ->  {c['path']}")
