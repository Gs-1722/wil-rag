@echo off
setlocal

REM --- create venv if missing ---
if not exist .venv (
  python -m venv .venv
)

REM --- activate venv ---
call .venv\Scripts\activate

REM --- upgrade pip and install deps ---
python -m pip install --upgrade pip
pip install -r requirements.txt

REM --- build the index ---
python scripts\ingest.py

REM --- launch the UI ---
streamlit run app\streamlit_app.py
