import io
import os
import json
import uuid
import sqlite3
import urllib.request
import urllib.error
import warnings
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

warnings.filterwarnings("ignore")

CSV_PATH = os.getenv("DATASET_CSV_PATH", "cleaned_indian_business_dataset.csv")
DB_PATH = os.getenv("SQLITE_DB_PATH", "w8d4_indian_business.db")
SESSION_STORE: dict[str, pd.DataFrame] = {}

def load_or_seed_df(csv_path: str = CSV_PATH) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        pd.DataFrame({
            "company_name": ["Apex FinTech", "TechCorp India", "DataSystems", "Ganga Logistics", "MetroRetail", "Bhaarats Retail"],
            "sector": ["Finance", "Technology", "Technology", "Logistics", "Retail", "Retail"],
            "state": ["Karnataka", "Karnataka", "Karnataka", "Delhi", "Maharashtra", "Maharashtra"],
            "annual_revenue_in_cr": [220.0, 150.0, 130.0, 90.0, 60.0, 45.0],
            "employees": [180, 450, 320, 300, 500, 1200]
        }).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path).copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "annual_revenue_in_cr" in df.columns and "employees" in df.columns:
        df["rev_per_employee_cr"] = (
            df["annual_revenue_in_cr"] / df["employees"].replace(0, np.nan)
        ).round(4)
    return df

def sync_sqlite(df: pd.DataFrame, db_path: str = DB_PATH) -> None:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        df.to_sql("indian_businesses", conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()

def is_safe_readonly_sql(sql: str) -> bool:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned or ";" in cleaned:
        return False
    upper = cleaned.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
        return False
    forbidden = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "TRUNCATE ", "CREATE ", "ATTACH ", "PRAGMA ")
    return not any(tok in upper for tok in forbidden)

def extract_insights(df: pd.DataFrame) -> list[str]:
    sector_rev = df.groupby("sector")["annual_revenue_in_cr"].sum().sort_values(ascending=False)
    state_rev = df.groupby("state")["annual_revenue_in_cr"].sum().sort_values(ascending=False)
    top_company = df.sort_values("annual_revenue_in_cr", ascending=False).iloc[0]
    top_eff = df.sort_values("rev_per_employee_cr", ascending=False).iloc[0]
    low_eff = df.sort_values("rev_per_employee_cr", ascending=True).iloc[0]
    total_rev = float(df["annual_revenue_in_cr"].sum())

    return [
        f"Portfolio Scale: Total annual revenue across {len(df)} tracked Indian businesses is Rs {total_rev:.2f} Cr.",
        f"Leading Company: {top_company['company_name']} leads standalone revenue at Rs {top_company['annual_revenue_in_cr']:.2f} Cr.",
        f"Sector Concentration: {sector_rev.index[0]} leads sector revenue (Rs {sector_rev.iloc[0]:.2f} Cr), followed by {sector_rev.index[1]} (Rs {sector_rev.iloc[1]:.2f} Cr).",
        f"State Footprint: {state_rev.index[0]} accounts for the largest geographic share (Rs {state_rev.iloc[0]:.2f} Cr).",
        f"Efficiency Gap: {top_eff['company_name']} leads at Rs {top_eff['rev_per_employee_cr']:.4f} Cr/emp vs. {low_eff['company_name']} at Rs {low_eff['rev_per_employee_cr']:.4f} Cr/emp."
    ]

def generate_summary(insights: list[str]) -> tuple[str, str]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    prompt = (
        "Summarize these 5 Indian Business Dataset insights in ~200 words (180-220 words) "
        "with revenue concentration, workforce efficiency, and one priority action:\n"
        + "\n".join(f"{i}. {line}" for i, line in enumerate(insights, start=1))
    )
    if api_key:
        payload = {
            "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "messages": [
                {"role": "system", "content": "Write concise, grounded executive summaries."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.25,
            "max_tokens": 350
        }
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "cynaris-w8d4/1.0"
            },
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip(), "groq_api"
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
            pass

    fallback = (
        f"Executive Summary — Indian Business Dataset: {insights[0]} "
        f"Top-line momentum is anchored by {insights[1]} Sector distribution shows "
        f"{insights[2]} Geographically, {insights[3]} Productivity analysis highlights "
        f"{insights[4]} Because staffing scale does not automatically match revenue efficiency, "
        f"leadership should prioritize high-margin Finance and Technology expansion in leading "
        f"states while auditing lower-efficiency units for automation and pricing discipline. "
        f"Embedding revenue-per-employee metrics into weekly CIA reviews keeps capital focused "
        f"on sustainable, repeatable growth."
    )
    return fallback, "deterministic_fallback"

def build_pptx_bytes(insights: list[str], summary: str, source: str) -> bytes:
    recommendations = [
        "P1 (0-30 Days): Expand high-margin Finance and Technology accounts in Karnataka and Maharashtra.",
        "P2 (30-90 Days): Audit staffing-to-revenue ratios in lower-efficiency units.",
        "P3 (Quarterly): Track revenue-per-employee and state concentration inside CIA dashboards."
    ]
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)
        blank = prs.slide_layouts[6]

        def add_slide(title: str, lines: list[str]):
            slide = prs.slides.add_slide(blank)
            tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.6), Inches(1.0))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = title
            p.font.size = Pt(28)
            p.font.bold = True

            bb = slide.shapes.add_textbox(Inches(0.8), Inches(1.7), Inches(11.6), Inches(4.8))
            btf = bb.text_frame
            btf.word_wrap = True
            for idx, line in enumerate(lines):
                bp = btf.paragraphs[0] if idx == 0 else btf.add_paragraph()
                bp.text = line
                bp.font.size = Pt(18)
                bp.space_after = Pt(12)

        add_slide("Indian Business Dataset — Executive Summary", [f"Engine: {source}", summary])
        for idx, ins in enumerate(insights, start=1):
            add_slide(f"Key Insight {idx} of 5", [ins])
        add_slide("Prioritized Recommendations", recommendations)

        buf = io.BytesIO()
        prs.save(buf)
        return buf.getvalue()
    except ImportError:
        payload = {
            "engine": source,
            "summary": summary,
            "insights": insights,
            "recommendations": recommendations
        }
        return json.dumps(payload, indent=2).encode("utf-8")

app = FastAPI(
    title="CIA Indian Business Analytics API",
    version="1.0.0",
    description="Production API for CSV upload, read-only SQL analytics, Groq executive summaries, and PPTX export."
)

# Seed default session on startup for smoke tests
DEFAULT_DF = load_or_seed_df(CSV_PATH)
SESSION_STORE["default"] = DEFAULT_DF
sync_sqlite(DEFAULT_DF, DB_PATH)

class AnalyzeRequest(BaseModel):
    session_id: str = "default"
    question: str

class SqlRequest(BaseModel):
    sql: str

@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(SESSION_STORE), "dataset": CSV_PATH}

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html><head><title>CIA Analytics Production API</title></head>
    <body style="font-family:Arial,sans-serif;margin:40px;">
      <h1>CIA Indian Business Analytics — Production</h1>
      <p>API is live. Visit <a href="/docs">/docs</a> for interactive OpenAPI documentation.</p>
      <ul>
        <li><code>GET /health</code></li>
        <li><code>POST /cia/upload</code></li>
        <li><code>POST /cia/analyze</code></li>
        <li><code>POST /cia/sql-analyst</code></li>
        <li><code>GET /cia/export-pptx?session_id=default</code></li>
      </ul>
    </body></html>
    """

@app.post("/cia/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}")

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "annual_revenue_in_cr" in df.columns and "employees" in df.columns:
        df["rev_per_employee_cr"] = (
            df["annual_revenue_in_cr"] / df["employees"].replace(0, np.nan)
        ).round(4)

    session_id = str(uuid.uuid4())[:8]
    SESSION_STORE[session_id] = df
    return {"session_id": session_id, "rows": len(df), "columns": df.columns.tolist()}

@app.post("/cia/analyze")
def analyze(req: AnalyzeRequest):
    if req.session_id not in SESSION_STORE:
        raise HTTPException(status_code=404, detail="Session not found.")
    df = SESSION_STORE[req.session_id]
    insights = extract_insights(df)
    summary, source = generate_summary(insights)
    return {
        "session_id": req.session_id,
        "question": req.question,
        "summary_engine": source,
        "executive_summary": summary,
        "insights_5": insights
    }

@app.post("/cia/sql-analyst")
def sql_analyst(req: SqlRequest):
    if not is_safe_readonly_sql(req.sql):
        raise HTTPException(status_code=400, detail="Only single read-only SELECT/WITH queries are allowed.")
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute(req.sql).fetchall()]
        return {"rows": rows, "count": len(rows)}
    except sqlite3.Error as exc:
        raise HTTPException(status_code=400, detail=f"SQL error: {exc}")
    finally:
        conn.close()

@app.get("/cia/export-pptx")
def export_pptx(session_id: str = "default"):
    if session_id not in SESSION_STORE:
        raise HTTPException(status_code=404, detail="Session not found.")
    df = SESSION_STORE[session_id]
    insights = extract_insights(df)
    summary, source = generate_summary(insights)
    content = build_pptx_bytes(insights, summary, source)
    is_pptx = content[:2] == b"PK"
    media_type = (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        if is_pptx else "application/json"
    )
    filename = "indian_business_report.pptx" if is_pptx else "indian_business_report.json"
    return StreamingResponse(
        io.BytesIO(content),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )

def write_deployment_configs() -> None:
    requirements = "\n".join([
        "fastapi>=0.115.0",
        "uvicorn>=0.30.0",
        "python-multipart>=0.0.9",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "python-pptx>=1.0.0",
        "pydantic>=2.0.0"
    ]) + "\n"
    with open("requirements.txt", "w", encoding="utf-8") as f:
        f.write(requirements)

    with open("Procfile", "w", encoding="utf-8") as f:
        f.write("web: uvicorn Week8_project_task_day4:app --host 0.0.0.0 --port ${PORT:-8000}\n")

    render_yaml = """services:
  - type: web
    name: cynaris-cia-analytics
    runtime: python
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn Week8_project_task_day4:app --host 0.0.0.0 --port $PORT
    envVars:
      - key: GROQ_MODEL
        value: llama-3.3-70b-versatile
"""
    with open("render.yaml", "w", encoding="utf-8") as f:
        f.write(render_yaml)

def run_smoke_tests() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200, r_health.text

    r_home = client.get("/")
    assert r_home.status_code == 200

    with open(CSV_PATH, "rb") as fh:
        r_up = client.post("/cia/upload", files={"file": (CSV_PATH, fh, "text/csv")})
    assert r_up.status_code == 200, r_up.text
    sid = r_up.json()["session_id"]

    r_ana = client.post("/cia/analyze", json={"session_id": sid, "question": "Summarize revenue & efficiency"})
    assert r_ana.status_code == 200, r_ana.text

    r_sql = client.post("/cia/sql-analyst", json={"sql": "SELECT sector, SUM(annual_revenue_in_cr) AS rev FROM indian_businesses GROUP BY sector"})
    assert r_sql.status_code == 200, r_sql.text

    r_bad_sql = client.post("/cia/sql-analyst", json={"sql": "DROP TABLE indian_businesses"})
    assert r_bad_sql.status_code == 400

    r_pptx = client.get(f"/cia/export-pptx?session_id={sid}")
    assert r_pptx.status_code == 200, r_pptx.text

    smoke_report = {
        "health": r_health.json(),
        "upload": r_up.json(),
        "analyze_engine": r_ana.json()["summary_engine"],
        "sql_rows": r_sql.json()["count"],
        "sql_guard_blocked_drop": r_bad_sql.status_code == 400,
        "pptx_bytes": len(r_pptx.content)
    }
    with open("w8d4_smoke_test_report.json", "w", encoding="utf-8") as f:
        json.dump(smoke_report, f, indent=2)
    print("SMOKE TEST PASSED:", json.dumps(smoke_report, indent=2))

if __name__ == "__main__":
    write_deployment_configs()
    run_smoke_tests()