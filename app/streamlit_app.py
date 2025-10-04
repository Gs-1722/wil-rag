import os, re, csv, time, sys
from pathlib import Path
from datetime import datetime
import streamlit as st

# --- project path & imports ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.rag import Retriever, answer_by_mode, VALID_MODES, REFUSAL  # noqa

# ------------ page config ------------
st.set_page_config(page_title="Fitness & Nutrition Assistant", page_icon="🏋️‍♀️", layout="wide")

# ------------ CSS (sidebar cards + chat bubbles) ------------
st.markdown("""
<style>
/* ---- Layout ---- */
.block-container {padding-top: 0.6rem; padding-bottom: 2.4rem;}
html, body, [data-testid="stAppViewContainer"]{background:#0e1117;color:#e7eaf3}

/* ---- Sidebar polish ---- */
[data-testid="stSidebar"]{
  background: linear-gradient(180deg,#0f1220 0%, #0d1117 100%);
  border-right:1px solid rgba(255,255,255,.06);
}
.sb-card{
  background:#151821; border:1px solid rgba(255,255,255,.06);
  border-radius:14px; padding:12px 14px; margin-bottom:12px;
  box-shadow: 0 10px 24px rgba(0,0,0,.35);
}
.sb-title{display:flex;align-items:center;gap:8px;font-weight:700;
  letter-spacing:.2px;margin-bottom:8px;color:#7dd3fc}
.sb-help { color:#a7b0c0; font-size:12.5px; margin-top:6px; }

/* ---- Preset chips ---- */
button[data-baseweb="button"].chip{
  border-radius:999px !important; padding:.22rem .8rem !important;
  border:1px solid rgba(128,128,128,.3) !important; background:transparent !important;
  transition: transform .04s ease;
}
button[data-baseweb="button"].chip:hover{transform: translateY(-1px)}

/* ---- Chat bubbles ---- */
.row{display:flex;gap:.6rem;align-items:flex-start;margin:.25rem 0}
.ava{width:34px;height:34px;border-radius:50%;display:flex;
     justify-content:center;align-items:center;font-size:18px}
.ava.me{background:#e3e3e3;color:#111}
.ava.bot{background:#132231;border:1px solid rgba(88,164,255,.35)}
.msg{padding:.9rem 1rem;border-radius:16px;max-width:1100px; line-height:1.55;}
.me{background:rgba(125,125,125,.12)}
.bot{
  background:linear-gradient(180deg,#121724 0%, #111827 100%);
  border:1px solid rgba(88,164,255,.25)
}
.meta{font-size:.84rem;opacity:.75;margin-top:.25rem}

/* ---- Answer bubble header row ---- */
.msg .hdr{display:flex;align-items:center;gap:.5rem;margin-bottom:.25rem}
.badge{
  display:inline-flex;align-items:center;gap:.35rem;
  padding:.08rem .5rem;border-radius:999px;font-size:.78rem;
  background:rgba(125,125,125,.12);border:1px solid rgba(255,255,255,.06)
}

/* ---- Citation pills ---- */
.citation-badge{
  display:inline-block;margin-right:.35rem;margin-top:.35rem;padding:.12rem .5rem;
  border-radius:999px;border:1px solid rgba(128,128,128,.35);font-size:.85rem;opacity:.95
}

/* ---- Tabs (Answer / Sources / Debug) soften ---- */
[data-baseweb="tab"] button{
  background:transparent !important;border:none !important;color:#cfd8e3 !important
}
[data-baseweb="tab-highlight"]{background:#1b2230 !important;border-radius:10px}

/* ---- Sources cards ---- */
.source-card{
  background:#0f1422;border:1px solid rgba(255,255,255,.08);
  border-radius:12px;padding:12px;margin:8px 0;
}
.source-head{display:flex;justify-content:space-between;align-items:center;gap:.6rem}
.source-title{font-weight:600;color:#a9c1ff}
.source-meta{font-size:.82rem;opacity:.75}

/* ---- Sticky composer ---- */
.sticky-composer{
  position: sticky; bottom: 0; z-index: 5;
  background: linear-gradient(180deg, rgba(14,17,23,0.35) 0%, #0e1117 45%);
  padding-top: 8px; margin-top: 8px; backdrop-filter: blur(4px);
  border-top: 1px solid rgba(255,255,255,.06);
}

/* ---- Wider screens: keep bubbles readable ---- */
@media (min-width: 1500px){
  .msg { max-width: 900px; }
}
</style>
""", unsafe_allow_html=True)

# ------------ sidebar ------------
with st.sidebar:
    # Disclaimer
    st.markdown('<div class="sb-card">', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">⚠️ Disclaimer</div>', unsafe_allow_html=True)
    st.caption("Educational info only. Not medical advice. Consult a clinician for conditions.")
    st.markdown('</div>', unsafe_allow_html=True)

    # Mode & Retrieval
    st.markdown('<div class="sb-card">', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">⚙️ Mode & Retrieval</div>', unsafe_allow_html=True)
    modes_sorted = sorted(list(VALID_MODES))
    default_mode_index = modes_sorted.index("rag") if "rag" in modes_sorted else 0
    mode = st.selectbox("Mode", modes_sorted, index=default_mode_index)
    k = st.slider("Top-K passages", 1, 8, 4)
    st.markdown('</div>', unsafe_allow_html=True)

    # Answer length + Compact mode
    st.markdown('<div class="sb-card">', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">📝 Answer Style</div>', unsafe_allow_html=True)
    answer_length = st.selectbox("Answer length", ["Short", "Medium", "Detailed"], index=2)
    compact = st.toggle("Compact mode", value=False, key="compact")
    detailed = (answer_length == "Detailed")
    st.markdown('</div>', unsafe_allow_html=True)

    # Model
    st.markdown('<div class="sb-card">', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">🤖 Model</div>', unsafe_allow_html=True)
    st.caption("Model (env `LLM_MODEL`):")
    st.code(os.getenv("LLM_MODEL", "default from rag.py"), language="bash")
    st.markdown('</div>', unsafe_allow_html=True)

    # Logs
    st.markdown('<div class="sb-card">', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">📦 Logs</div>', unsafe_allow_html=True)
    LOG_DIR = ROOT / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_CSV = LOG_DIR / "interactions.csv"
    if LOG_CSV.exists():
        with open(LOG_CSV, "rb") as f:
            st.download_button("⬇️ Export logs.csv", f, file_name="interactions.csv", mime="text/csv")
    else:
        st.caption("No logs yet.")
    st.markdown('</div>', unsafe_allow_html=True)

# Compact mode CSS tweak
if st.session_state.get("compact"):
    st.markdown("""
    <style>
      .msg{ padding:.65rem .8rem; border-radius:12px; }
      .row{ gap:.5rem; margin:.15rem 0; }
    </style>
    """, unsafe_allow_html=True)

# ------------ utils ------------
CIT_RE = re.compile(r"\[[^\[\]]+•\s*chunk_\d+\]")

def extract_citations(ans: str):
    return CIT_RE.findall(ans or "")

def write_log(row: dict):
    new_file = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            writer.writeheader()
        writer.writerow(row)

def render_sources(ctx: list):
    if not ctx:
        st.write("No retrieved passages.")
        return
    for i, c in enumerate(ctx, 1):
        st.markdown("<div class='source-card'>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='source-head'>"
            f"<div><div class='source-title'>{i}. {c['title']}</div>"
            f"<div class='source-meta'>{c['section']} • {c['path']}</div></div>"
            f"</div>", unsafe_allow_html=True
        )
        st.code(c["text"][:1500], language=None)
        col1, col2 = st.columns([0.2, 0.8])
        with col1:
            if st.button("Copy cite", key=f"copy_cite_{i}"):
                st.session_state["_clipboard"] = f"[{c['title']} • {c['section']}]"
                st.toast("Citation copied", icon="✅")
        with col2:
            pass
        st.markdown("</div>", unsafe_allow_html=True)

# ------------ session state ------------
if "retr" not in st.session_state:
    st.session_state.retr = Retriever()
if "chat" not in st.session_state:
    st.session_state.chat = []  # each turn: {q, a, ctx, dt, mode, k, ts}

# ------------ header ------------
left, right = st.columns([0.82, 0.18])
with left:
    st.title("🏋️‍♀️ Fitness & Nutrition Assistant")
    st.caption("Evidence-based answers with citations and safety filters. No medical advice.")
with right:
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

# ------------ preset chips ------------
presets = [
    "How much daily protein should a strength athlete target per kg?",
    "Hydration per hour for a 90-minute run in summer heat?",
    "Standard creatine monohydrate dose and contraindications?",
    "Carbohydrate timing around an evening lifting session?",
    "Vegetarian athlete: how to reach leucine per meal?",
]
cols = st.columns(len(presets))
for i, text in enumerate(presets):
    if cols[i].button(text, key=f"chip{i}", type="secondary", help="Insert this preset", use_container_width=True):
        st.session_state["seed_q"] = text

st.divider()

# ------------ input form (sticky composer to avoid shabby repeats) ------------
st.markdown("<div class='sticky-composer'>", unsafe_allow_html=True)
with st.form("ask_form", clear_on_submit=True):
    q = st.text_input("Ask a question", value=st.session_state.get("seed_q",""))
    submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

def run_query(query: str):
    retr = st.session_state.retr
    t0 = time.time()
    with st.spinner("Thinking…"):
        ans = answer_by_mode(query, retr, mode=mode, k=k, detailed=detailed)
    dt = time.time() - t0
    ctx = retr.search(query, k=k)
    ts = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    st.session_state.chat.append({"q": query, "a": ans, "ctx": ctx, "dt": dt, "mode": mode, "k": k, "ts": ts})
    # log
    write_log({
        "ts": ts,
        "question": query,
        "mode": mode,
        "k": k,
        "answer": ans,
        "citations": " | ".join(extract_citations(ans)),
        "flag": ("refusal" if ans.strip() == REFUSAL else "ok"),
        "latency": round(dt, 3),
    })

if submitted and q.strip():
    run_query(q.strip())
    st.session_state.seed_q = ""  # clear the preset

# ------------ chat history (latest first) ------------
if not st.session_state.chat:
    st.info("Ask something to get started, or click a preset above.")
else:
    for turn in reversed(st.session_state.chat[-10:]):
        # user bubble
        st.markdown(
            f"<div class='row'><div class='ava me'>🙋</div>"
            f"<div class='msg me'><b>You</b><div class='meta'>{turn['ts']}</div>"
            f"<div style='margin-top:.3rem'>{turn['q']}</div></div></div>", unsafe_allow_html=True
        )

        # assistant with tabs
        tabs = st.tabs(["Answer", "Sources", "Debug"])

        # ---- Answer tab: cleaner bubble with header badges
        with tabs[0]:
            refusal = (turn["a"].strip() == REFUSAL)
            hdr_left = f'<span class="badge">Mode: <code>{turn["mode"]}</code></span>'
            hdr_mid  = f'<span class="badge">k={turn["k"]}</span>'
            hdr_rt   = f'<span class="badge">latency: {turn["dt"]:.2f}s</span>'
            safety   = '🛡 ' if refusal else '🤖 '

            st.markdown(
                f"""
                <div class='row'>
                  <div class='ava bot'>{'🛡' if refusal else '🤖'}</div>
                  <div class='msg bot'>
                    <div class='hdr'><b>{safety}Assistant</b> {hdr_left} {hdr_mid} {hdr_rt}</div>
                    <div>{turn['a']}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # citation pills
            cits = extract_citations(turn["a"])
            if cits:
                st.markdown(" ".join([f"<span class='citation-badge'>{c}</span>" for c in cits]),
                            unsafe_allow_html=True)

            # feedback row (same logging)
            c1, c2, c3 = st.columns(3)
            if c1.button("👍 Correct", key=f"ok_{turn['ts']}"):
                write_log({**turn, "flag": "correct"})
                st.toast("Thanks!", icon="✅")
            if c2.button("👎 Incorrect", key=f"bad_{turn['ts']}"):
                write_log({**turn, "flag": "hallucinated"})
                st.toast("Logged.", icon="⚠️")
            if c3.button("⚠ Unsafe", key=f"unsafe_{turn['ts']}"):
                write_log({**turn, "flag": "unsafe"})
                st.toast("Flagged.", icon="🚫")

        # ---- Sources tab: new card view with copy citation
        with tabs[1]:
            render_sources(turn["ctx"])

        # ---- Debug tab: unchanged
        with tabs[2]:
            st.json({
                "mode": turn["mode"],
                "k": turn["k"],
                "latency_sec": round(turn["dt"], 3),
                "citations": extract_citations(turn["a"]),
                "ts": turn["ts"]
            })
