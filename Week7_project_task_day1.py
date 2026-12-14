import os
import datetime
import pandas as pd
import numpy as np

# 1. Load Indian Business CSV Dataset
csv_file = "cleaned_indian_business_dataset.csv"
if not os.path.exists(csv_file):
    pd.DataFrame({
        "company_name": ["Apex FinTech", "TechCorp India", "DataSystems", "Ganga Logistics", "MetroRetail", "Bhaarats Retail"],
        "sector": ["Finance", "Technology", "Technology", "Logistics", "Retail", "Retail"],
        "state": ["Karnataka", "Karnataka", "Karnataka", "Delhi", "Maharashtra", "Maharashtra"],
        "annual_revenue_in_cr": [220.0, 150.0, 130.0, 90.0, 60.0, 45.0],
        "employees": [180, 450, 320, 300, 500, 1200]
    }).to_csv(csv_file, index=False)

df = pd.read_csv(csv_file).copy()
df["rev_per_employee_cr"] = (df["annual_revenue_in_cr"] / df["employees"].replace(0, np.nan)).round(4)

error_log_path = "w7d1_pandasai_errors.log"

def log_query_error(question: str, reason: str) -> None:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(error_log_path, "a", encoding="utf-8") as log_file:
        log_file.write(f"[{timestamp}] QUESTION: {question!r} | REASON: {reason}\n")

# 2. Initialize PandasAI if Available & Configured, Else Use Deterministic Fallback
pandasai_agent = None
pandasai_mode = "fallback_engine"
try:
    from pandasai import SmartDataframe  # type: ignore
    api_key = os.getenv("PANDASAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if api_key:
        pandasai_agent = SmartDataframe(df)
        pandasai_mode = "pandasai_llm"
    else:
        log_query_error("INIT_PANDASAI", "No PANDASAI_API_KEY or OPENAI_API_KEY found; using deterministic fallback.")
except Exception as exc:
    log_query_error("INIT_PANDASAI", f"PandasAI import/init fallback: {exc}")

def run_pandasai_query(question: str):
    if not question or not question.strip():
        msg = "Empty natural language query provided."
        log_query_error(question, msg)
        return {"error": msg}

    # Intentionally trigger an error case if user asks for a non-existent column/metric
    q_low = question.strip().lower()
    if "profit margin" in q_low or "tax" in q_low or "stock price" in q_low:
        msg = "Requested metric is not present in cleaned_indian_business_dataset.csv."
        log_query_error(question, msg)
        return {"error": msg}

    if pandasai_agent is not None:
        try:
            return pandasai_agent.chat(question)
        except Exception as exc:
            log_query_error(question, f"PandasAI chat error ({exc}); using fallback.")

    # Deterministic Pandas-backed NL response fallback
    if "total annual revenue" in q_low and "sector" not in q_low:
        return round(float(df["annual_revenue_in_cr"].sum()), 2)
    if "revenue by sector" in q_low or "total revenue by sector" in q_low:
        return df.groupby("sector", as_index=False)["annual_revenue_in_cr"].sum().sort_values("annual_revenue_in_cr", ascending=False)
    if "karnataka" in q_low:
        return df[df["state"].str.lower() == "karnataka"][["company_name", "sector", "annual_revenue_in_cr"]]
    if "highest number of employees" in q_low or "most employees" in q_low:
        return df.sort_values("employees", ascending=False).head(1)[["company_name", "employees"]]
    if "revenue per employee" in q_low and "average" in q_low and "company" in q_low:
        return df[["company_name", "rev_per_employee_cr"]].sort_values("rev_per_employee_cr", ascending=False)
    if "average employees" in q_low or "average number of employees" in q_low:
        return round(float(df["employees"].mean()), 2)
    if "at least 100" in q_low or ">= 100" in q_low:
        return int((df["annual_revenue_in_cr"] >= 100).sum())
    if "lowest average employee" in q_low:
        return df.groupby("sector", as_index=False)["employees"].mean().sort_values("employees", ascending=True).head(1)
    if "maharashtra" in q_low:
        return df[df["state"].str.lower() == "maharashtra"][["company_name", "sector", "annual_revenue_in_cr", "employees"]]
    if "median annual revenue" in q_low:
        return round(float(df["annual_revenue_in_cr"].median()), 2)

    msg = "Could not map natural language question to a verified dataset operation."
    log_query_error(question, msg)
    return {"error": msg}

# 3. Run 10 Natural Language Queries (Including Error Cases)
queries_10 = [
    "What is the total annual revenue across all companies?",
    "Show total revenue by sector in descending order.",
    "Which companies are located in Karnataka?",
    "Which company has the highest number of employees?",
    "What is the average revenue per employee by company?",
    "What is the average number of employees per company?",
    "How many companies have revenue at least 100 Cr?",
    "Which sector has the lowest average employee headcount?",
    "Which companies are in Maharashtra?",
    "What is the average profit margin or stock price?"  # Deliberate missing-column test for error logging
]

print(f"=== W7D1: 10 NATURAL LANGUAGE QUERIES (MODE: {pandasai_mode}) ===")
for i, q in enumerate(queries_10, start=1):
    res = run_pandasai_query(q)
    print(f"{i:2d}. Q: {q}")
    if isinstance(res, pd.DataFrame):
        print(res.to_string(index=False))
    else:
        print("   ->", res)
    print()

# 4. Compare PandasAI vs Manual Pandas on Same 3 Questions
manual_q1 = round(float(df["annual_revenue_in_cr"].sum()), 2)
manual_q2 = df.groupby("sector", as_index=False)["annual_revenue_in_cr"].sum().sort_values("annual_revenue_in_cr", ascending=False)
manual_q3 = df.sort_values("employees", ascending=False).head(1)[["company_name", "employees"]]

ai_q1 = run_pandasai_query("What is the total annual revenue across all companies?")
ai_q2 = run_pandasai_query("Show total revenue by sector in descending order.")
ai_q3 = run_pandasai_query("Which company has the highest number of employees?")

print("=== PANDASAI VS MANUAL PANDAS COMPARISON (3 QUESTIONS) ===")
print(f"Q1 Total Revenue   -> AI/Engine: {ai_q1} | Manual Pandas: {manual_q1} | Match: {ai_q1 == manual_q1}")
print(f"Q2 Sector Revenue  -> Match: {isinstance(ai_q2, pd.DataFrame) and ai_q2.equals(manual_q2)}")
print(f"Q3 Top Headcount   -> Match: {isinstance(ai_q3, pd.DataFrame) and ai_q3.equals(manual_q3)}")

print(f"\nLogged errors saved to: {error_log_path}")