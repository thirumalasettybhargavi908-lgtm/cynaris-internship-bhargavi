import io
import os
import uuid
import json
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

csv_path = "cleaned_indian_business_dataset.csv"
if not os.path.exists(csv_path):
    pd.DataFrame({
        "company_name": ["Apex FinTech", "TechCorp India", "DataSystems", "Ganga Logistics", "MetroRetail", "Bhaarats Retail"],
        "sector": ["Finance", "Technology", "Technology", "Logistics", "Retail", "Retail"],
        "state": ["Karnataka", "Karnataka", "Karnataka", "Delhi", "Maharashtra", "Maharashtra"],
        "annual_revenue_in_cr": [220.0, 150.0, 130.0, 90.0, 60.0, 45.0],
        "employees": [180, 450, 320, 300, 500, 1200]
    }).to_csv(csv_path, index=False)

# In-memory session store (stores parsed DataFrames by session_id)
SESSION_STORE: dict[str, pd.DataFrame] = {}

app = FastAPI(title="W7D5 CIA Data Analyst Mode — Full Feature API")

class AnalyzeRequest(BaseModel):
    session_id: str
    question: str

@app.post("/cia/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "annual_revenue_in_cr" in df.columns and "employees" in df.columns:
        df["rev_per_employee_cr"] = (df["annual_revenue_in_cr"] / df["employees"].replace(0, np.nan)).round(4)

    session_id = str(uuid.uuid4())[:8]
    SESSION_STORE[session_id] = df
    return {
        "session_id": session_id,
        "filename": file.filename,
        "rows": len(df),
        "columns": df.columns.tolist()
    }
def run_analysis(df: pd.DataFrame, question: str) -> dict:
    q_low = question.strip().lower()
    answer_text = ""
    labels, values, chart_title, chart_type = [], [], "Analysis Chart", "bar"

    pandasai_note = "deterministic_fallback"
    try:
        from pandasai import SmartDataframe  # type: ignore
        if os.getenv("PANDASAI_API_KEY") or os.getenv("OPENAI_API_KEY"):
            sdf = SmartDataframe(df)
            ai_res = sdf.chat(question)
            answer_text = str(ai_res)
            pandasai_note = "pandasai_llm"
    except Exception:
        pass

    if "sector" in q_low and "revenue" in q_low:
        grp = df.groupby("sector", as_index=False)["annual_revenue_in_cr"].sum().sort_values("annual_revenue_in_cr", ascending=False)
        labels = grp["sector"].tolist()
        values = [round(float(v), 2) for v in grp["annual_revenue_in_cr"].tolist()]
        chart_title = "Total Revenue by Sector (₹ Cr)"
        chart_type = "bar"
        if not answer_text:
            answer_text = f"Top sector is {labels[0]} with ₹{values[0]:.2f} Cr in total revenue."
    elif "state" in q_low and "revenue" in q_low:
        grp = df.groupby("state", as_index=False)["annual_revenue_in_cr"].sum().sort_values("annual_revenue_in_cr", ascending=False)
        labels = grp["state"].tolist()
        values = [round(float(v), 2) for v in grp["annual_revenue_in_cr"].tolist()]
        chart_title = "Revenue Share by State (₹ Cr)"
        chart_type = "pie"
        if not answer_text:
            answer_text = f"Leading state is {labels[0]} with ₹{values[0]:.2f} Cr in revenue."
    elif "employee" in q_low and "sector" in q_low:
        grp = df.groupby("sector", as_index=False)["employees"].sum().sort_values("employees", ascending=False)
        labels = grp["sector"].tolist()
        values = [int(v) for v in grp["employees"].tolist()]
        chart_title = "Total Employees by Sector"
        chart_type = "bar"
        if not answer_text:
            answer_text = f"{labels[0]} employs the largest workforce with {values[0]} employees."
    elif "efficiency" in q_low or "per employee" in q_low:
        sub = df.sort_values("rev_per_employee_cr", ascending=False)
        labels = sub["company_name"].tolist()
        values = [round(float(v), 4) for v in sub["rev_per_employee_cr"].tolist()]
        chart_title = "Revenue per Employee by Company (₹ Cr/Emp)"
        chart_type = "bar"
        if not answer_text:
            answer_text = f"Most efficient company is {labels[0]} at ₹{values[0]:.4f} Cr per employee."
    else:
        sub = df.sort_values("annual_revenue_in_cr", ascending=False).head(10)
        labels = sub["company_name"].tolist()
        values = [round(float(v), 2) for v in sub["annual_revenue_in_cr"].tolist()]
        chart_title = "Top Companies by Annual Revenue (₹ Cr)"
        chart_type = "bar"
        if not answer_text:
            answer_text = f"Highest revenue company is {labels[0]} at ₹{values[0]:.2f} Cr."
    plotly_json = {
        "data": [{"type": chart_type, "x": labels, "y": values} if chart_type != "pie" else {"type": "pie", "labels": labels, "values": values}],
        "layout": {"title": chart_title}
    }
    chartjs_data = {
        "type": chart_type,
        "title": chart_title,
        "labels": labels,
        "datasets": [{
            "label": chart_title,
            "data": values,
            "backgroundColor": ["#0f766e", "#0284c7", "#f59e0b", "#6366f1", "#10b981", "#ec4899"]
        }]
    }
    return {
        "question": question,
        "engine": pandasai_note,
        "answer": answer_text,
        "plotly_json": plotly_json,
        "chartjs_data": chartjs_data
    }
@app.post("/cia/analyze")
def analyze_data(req: AnalyzeRequest):
    if req.session_id not in SESSION_STORE:
        raise HTTPException(status_code=404, detail="Session not found. Upload a CSV first.")
    return run_analysis(SESSION_STORE[req.session_id], req.question)

client = TestClient(app)
with open(csv_path, "rb") as f:
    upload_resp = client.post("/cia/upload", files={"file": (csv_path, f, "text/csv")})
print("=== CSV UPLOAD TEST ===")
print(upload_resp.status_code, upload_resp.json())
sid = upload_resp.json()["session_id"]
test_5_queries = [
    "Show total revenue by sector.",
    "Show revenue share by state.",
    "Show total employees by sector.",
    "Rank companies by revenue per employee efficiency.",
    "Which companies have the highest annual revenue?"
]
query_results = []
print("\n=== TESTING 5 QUERIES (ANSWER + PLOTLY JSON + CHART.JS PAYLOAD) ===")
for i, q in enumerate(test_5_queries, start=1):
    r = client.post("/cia/analyze", json={"session_id": sid, "question": q})
    payload = r.json()
    query_results.append(payload)
    print(f"{i}. Q: {q}")
    print(f"   Answer     : {payload['answer']}")
    print(f"   Chart Type : {payload['chartjs_data']['type']} | Labels: {len(payload['chartjs_data']['labels'])}\n")

frontend_html = "w7d5_cia_frontend.html"
with open(frontend_html, "w", encoding="utf-8") as f:
    f.write(f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>W7D5 CIA Data Analyst Mode — Full Feature</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
    .card {{ background: #fff; border-radius: 8px; padding: 20px; max-width: 900px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); margin-bottom: 18px; }}
    button {{ background: #0f766e; color: #fff; border: none; padding: 8px 14px; border-radius: 5px; cursor: pointer; margin: 4px 4px 4px 0; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>CIA Data Analyst Mode — CSV Upload + Chart.js</h1>
    <p>Upload a CSV in the live FastAPI app or explore the 5 verified query results below:</p>
    <div id="buttons"></div>
    <p id="answer" style="font-weight:bold; color:#0f766e; margin-top:12px;"></p>
  </div>
  <div class="card">
    <canvas id="ciaChart" height="120"></canvas>
  </div>
  <script>
    const results = {json.dumps(query_results)};
    const btnDiv = document.getElementById("buttons");
    const ansEl = document.getElementById("answer");
    let chartInstance = null;
    function renderResult(idx) {{
      const item = results[idx];
      ansEl.textContent = "Answer: " + item.answer;
      const ctx = document.getElementById("ciaChart").getContext("2d");
      if (chartInstance) chartInstance.destroy();
      chartInstance = new Chart(ctx, {{
        type: item.chartjs_data.type,
        data: {{
          labels: item.chartjs_data.labels,
          datasets: item.chartjs_data.datasets
        }},
        options: {{
          responsive: true,
          plugins: {{
            title: {{ display: true, text: item.chartjs_data.title }}
          }}
        }}
      }});
    }}
    results.forEach((item, idx) => {{
      const b = document.createElement("button");
      b.textContent = (idx + 1) + ". " + item.question;
      b.onclick = () => renderResult(idx);
      btnDiv.appendChild(b);
    }});
    renderResult(0);
  </script>
</body>
</html>""")
print(f"Exported interactive Chart.js CIA Frontend: {frontend_html}")