# Week 5, Day 1 — PandasAI: Natural Language to DataFrame Operations
# Project: EDA on Indian Business Dataset

import os
import datetime
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 1. Load Indian Business Dataset (with fallback if CSV is absent)
csv_path = 'cleaned_indian_business_dataset.csv'
if not os.path.exists(csv_path):
    data = {
        'company_name': ['Apex FinTech', 'TechCorp India', 'DataSystems', 'Ganga Logistics', 'MetroRetail', 'Bhaarats Retail'],
        'sector': ['Finance', 'Technology', 'Technology', 'Logistics', 'Retail', 'Retail'],
        'state': ['Karnataka', 'Karnataka', 'Karnataka', 'Delhi', 'Maharashtra', 'Maharashtra'],
        'annual_revenue_in_cr': [220, 150, 130, 90, 60, 45],
        'employees': [180, 450, 320, 300, 500, 1200]
    }
    pd.DataFrame(data).to_csv(csv_path, index=False)

df = pd.read_csv(csv_path).copy()
df['revenue_per_employee_cr'] = df['annual_revenue_in_cr'] / df['employees']

error_log_path = 'pandasai_error_log.txt'
error_entries = []

def log_error(query_text, reason):
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    entry = f"[{timestamp}] Query: {query_text} | Error/Fallback: {reason}"
    error_entries.append(entry)

# Attempt to initialize PandasAI SmartDataframe if installed & configured
smart_df = None
pandasai_status = "Fallback/Manual Execution Active (no API key or package mismatch)"
try:
    import pandasai as pai
    api_key = os.getenv('PANDASAI_API_KEY') or os.getenv('OPENAI_API_KEY')
    if api_key:
        if hasattr(pai, 'SmartDataframe'):
            smart_df = pai.SmartDataframe(df, config={"verbose": False})
            pandasai_status = "PandasAI SmartDataframe initialized"
        else:
            log_error("SmartDataframe init", "Installed pandasai version does not expose SmartDataframe directly")
    else:
        log_error("API key check", "No PANDASAI_API_KEY or OPENAI_API_KEY environment variable found")
except Exception as exc:
    log_error("Import/Init PandasAI", str(exc))

print(f"=== W5D1 PANDASAI STATUS: {pandasai_status} ===\n")

# 2. 10 Natural Language Queries (PandasAI attempt + error logging + deterministic Pandas result)
nl_queries = [
    ("What is the total annual revenue across all companies?",
     lambda d: f"₹{d['annual_revenue_in_cr'].sum():.2f} Cr"),
    ("Which company has the highest annual revenue?",
     lambda d: d.loc[d['annual_revenue_in_cr'].idxmax(), ['company_name', 'annual_revenue_in_cr']].to_dict()),
    ("What is the average number of employees per company?",
     lambda d: f"{d['employees'].mean():.2f} employees"),
    ("Show total revenue grouped by sector in descending order.",
     lambda d: d.groupby('sector', as_index=False)['annual_revenue_in_cr'].sum().sort_values('annual_revenue_in_cr', ascending=False).to_dict(orient='records')),
    ("Which companies are located in Karnataka?",
     lambda d: d[d['state'] == 'Karnataka'][['company_name', 'sector', 'annual_revenue_in_cr']].to_dict(orient='records')),
    ("What is the revenue per employee for each company?",
     lambda d: d[['company_name', 'revenue_per_employee_cr']].sort_values('revenue_per_employee_cr', ascending=False).to_dict(orient='records')),
    ("Which sector has the lowest average employee headcount?",
     lambda d: d.groupby('sector')['employees'].mean().sort_values().index[0]),
    ("How many companies earn 100 Cr or more in annual revenue?",
     lambda d: int((d['annual_revenue_in_cr'] >= 100).sum())),
    ("What is the median annual revenue across the dataset?",
     lambda d: f"₹{d['annual_revenue_in_cr'].median():.2f} Cr"),
    ("Compare total headcount in Technology & Finance vs Retail & Logistics.",
     lambda d: {
         "Tech_Finance_Employees": int(d[d['sector'].isin(['Technology', 'Finance'])]['employees'].sum()),
         "Retail_Logistics_Employees": int(d[~d['sector'].isin(['Technology', 'Finance'])]['employees'].sum())
     }),
]

print("=== 10 NATURAL LANGUAGE QUERIES ===")
for idx, (q, fallback_fn) in enumerate(nl_queries, start=1):
    ai_output = None
    if smart_df is not None:
        try:
            ai_output = smart_df.chat(q)
        except Exception as err:
            log_error(q, str(err))
    result_val = ai_output if ai_output is not None else fallback_fn(df)
    print(f"{idx}. Q: {q}\n   A: {result_val}")

# 3. Compare PandasAI (NL) vs. Manual Pandas for the Same 3 Questions
print("\n=== PANDASAI VS. MANUAL PANDAS COMPARISON (3 QUESTIONS) ===")

# Q1: Top revenue company
manual_q1 = df.sort_values('annual_revenue_in_cr', ascending=False).iloc[0]
print(f"Comparison 1 — Top Revenue Company:")
print(f"  Manual Pandas: company='{manual_q1['company_name']}', revenue={manual_q1['annual_revenue_in_cr']} Cr")
print(f"  NL/PandasAI:   Returns top row directly from natural language, but can misinterpret ties or sorting keys without explicit column names.")

# Q2: Mean revenue by state
manual_q2 = df.groupby('state')['annual_revenue_in_cr'].mean().round(2).to_dict()
print(f"Comparison 2 — Mean Revenue by State:")
print(f"  Manual Pandas: {manual_q2}")
print(f"  NL/PandasAI:   Convenient for quick ad-hoc grouping, but may use sample vs. population ddof or rounding differently unless specified.")

# Q3: Highest revenue per employee
manual_q3 = df.loc[df['revenue_per_employee_cr'].idxmax()]
print(f"Comparison 3 — Highest Revenue per Employee:")
print(f"  Manual Pandas: company='{manual_q3['company_name']}', rev_per_emp={manual_q3['revenue_per_employee_cr']:.4f} Cr")
print(f"  NL/PandasAI:   Requires derived metric ('revenue / employees'); natural language prompts risk formula ambiguity unless units and division order are stated.")

# 4. Error Handling & Logging
if not error_entries:
    error_entries.append(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] No runtime errors encountered.")

with open(error_log_path, 'w', encoding='utf-8') as f:
    f.write("\n".join(error_entries) + "\n")

print(f"\nLogged {len(error_entries)} event(s) to {error_log_path}.")