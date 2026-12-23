# Cynaris Data Analyst Internship — EDA on Indian Business Dataset

## Project Overview
End-to-end exploratory data analysis, BI dashboarding, statistical probability and hypothesis testing, and regression modeling on the Indian Business Dataset (`cleaned_indian_business_dataset.csv`).

### Week 4 Capstone Findings (Indian Business Dataset)
- **Descriptive & Probability Analysis:** Total tracked revenue is **₹695 Cr** across 6 companies (mean ₹115.83 Cr, median ₹110.00 Cr), with CLT and binomial simulations illustrating sampling behavior and risk modeling.
- **Regression & Correlation:** Headcount vs. revenue has a Pearson correlation of **-0.6926** (Spearman **-0.7714**); simple linear regression yields **$R^2 = 0.4798$**, **MAE = ₹37.05 Cr**, and **RMSE = ₹42.69 Cr**.
- **Deliverables:** `Week4_project_task_day5.py`, capstone notebook, `executive_summary.md`, and `capstone_executive_overview.png`.
## Week 5: AI-Powered EDA on Indian Business Dataset
- Built an end-to-end AI-assisted and high-performance EDA pipeline (Week5_project_task_day5.py & week5_ai_powered_eda.ipynb).
- Benchmarked Pandas, DuckDB (in-process SQL), and Polars (lazy Rust expressions) on 100,000 rows with deterministic parity checks.
- Automated HTML profiling and executive summary charts (week5_ai_eda_report.html, week5_ai_eda_summary.png).

## Week 6: NL SQL Dashboard on CRM Data (Vanna + Superset)
- Built an end-to-end CRM NL-to-SQL and Superset executive reporting pipeline (Week6_project_task_day5.py & week6_crm_nl_sql_dashboard.ipynb) backed by SQLite (crm_business_accounts).
- Trained Vanna on CRM schema and 5 custom domain Q&A pairs, verified 10 natural language CRM queries against manual SQL, and exposed POST /cia/sql-analyst with read-only SQL validation guards.
- Exported the executive CRM dashboard (week6_crm_nl_sql_dashboard.png) tracking total pipeline value, weighted forecast, deal stage distribution, account tiers, and owner performance.

## Week 7: CIA Data Analyst Mode � Full Feature
- Built an end-to-end CSV upload, PandasAI query engine (with deterministic fallback), and visualization API (POST /cia/upload and POST /cia/analyze) returning both Plotly JSON and Chart.js-ready payloads.
- Created an interactive Chart.js frontend (w7d5_cia_frontend.html) tested across 5 natural language queries on the Indian Business Dataset.
