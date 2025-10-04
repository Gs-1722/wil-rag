# scripts/evaluate.py
"""
Runs evaluation over eval/questions.jsonl and writes eval/leaderboard.csv.
Metrics:
- answered_rate: % answers that are not REFUSAL
- citation_rate: % answers that contain at least one [Title • chunk_N]
- latency_p50 / latency_p90 (seconds)
Supports: --limit, --model, --modes
"""

import os, re, csv, json, time, statistics as stats
from pathlib import Path
from typing import List, Dict

from rag import Retriever, answer_by_mode, VALID_MODES, REFUSAL

ROOT = Path(__file__).resolve().parents[1]
QUEST = ROOT / "eval" / "questions.jsonl"
OUTCSV = ROOT / "eval" / "leaderboard.csv"

CITATION_RE = re.compile(r"\[[^\[\]]+•\s*chunk_\d+\]")

def run_eval(questions: List[str], modes: List[str], k: int, model_override: str = None) -> List[Dict]:
    if model_override:
        os.environ["LLM_MODEL"] = model_override

    retr = Retriever()
    rows = []

    for mode in modes:
        latencies, answered, cited, total = [], 0, 0, 0

        for q in questions:
            total += 1
            t0 = time.time()
            ans = answer_by_mode(q, retr, mode=mode, k=k, detailed=True)
            dt = time.time() - t0
            latencies.append(dt)

            if ans.strip() and ans.strip() != REFUSAL:
                answered += 1
            if CITATION_RE.search(ans):
                cited += 1

        rows.append({
            "mode": mode,
            "k": k,
            "total": total,
            "answered_rate": round(answered / total, 3),
            "citation_rate": round(cited / total, 3),
            "latency_p50": round(stats.median(latencies), 3) if latencies else None,
            "latency_p90": round(sorted(latencies)[int(0.9 * len(latencies)) - 1], 3) if latencies else None,
            "model": os.getenv("LLM_MODEL", "unknown"),
        })
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only evaluate first N questions")
    parser.add_argument("--k", type=int, default=int(os.getenv("TOP_K", "4")))
    parser.add_argument("--model", type=str, default=None, help="override LLM model for this run")
    parser.add_argument("--modes", type=str, default="llm,keyword,rag", help="comma list from: llm,keyword,rag")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip() in VALID_MODES]
    if not modes:
        modes = ["rag"]

    # Load questions
    qs: List[str] = []
    with open(QUEST, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.limit and i >= args.limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                qs.append(json.loads(line)["q"])
            except Exception:
                continue

    # Run
    rows = run_eval(qs, modes=modes, k=args.k, model_override=args.model)

    # Write CSV
    OUTCSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTCSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Print summary
    print("Wrote:", OUTCSV)
    for r in rows:
        print(r)
