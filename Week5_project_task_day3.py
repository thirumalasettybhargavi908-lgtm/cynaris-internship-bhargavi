import os
import time
import pandas as pd
import numpy as np
import duckdb
import polars as pl
import warnings
warnings.filterwarnings('ignore')

# 1. Load Indian Business Dataset & Scale to a 100,000-Row CSV
base_csv = 'cleaned_indian_business_dataset.csv'
if not os.path.exists(base_csv):
    base_df = pd.DataFrame({
        'company_name': ['Apex FinTech', 'TechCorp India', 'DataSystems', 'Ganga Logistics', 'MetroRetail', 'Bhaarats Retail'],
        'sector': ['Finance', 'Technology', 'Technology', 'Logistics', 'Retail', 'Retail'],
        'state': ['Karnataka', 'Karnataka', 'Karnataka', 'Delhi', 'Maharashtra', 'Maharashtra'],
        'annual_revenue_in_cr': [220.0, 150.0, 130.0, 90.0, 60.0, 45.0],
        'employees': [180, 450, 320, 300, 500, 1200]
    })
    base_df.to_csv(base_csv, index=False)
else:
    base_df = pd.read_csv(base_csv)

large_csv = 'indian_business_100k.csv'
target_rows = 100_000
if not os.path.exists(large_csv):
    rng = np.random.default_rng(42)
    repeats = (target_rows // len(base_df)) + 1
    df_100k = pd.concat([base_df] * repeats, ignore_index=True).iloc[:target_rows].copy()
    df_100k['record_id'] = np.arange(1, target_rows + 1)
    df_100k['quarter'] = rng.choice(['Q1', 'Q2', 'Q3', 'Q4'], size=target_rows)
    df_100k['annual_revenue_in_cr'] = (
        df_100k['annual_revenue_in_cr'] * rng.uniform(0.85, 1.15, size=target_rows)
    ).round(2)
    df_100k['employees'] = np.maximum(
        50, (df_100k['employees'] * rng.uniform(0.90, 1.10, size=target_rows)).round().astype(int)
    )
    df_100k.to_csv(large_csv, index=False)

print(f"Dataset ready: {large_csv} ({target_rows:,} rows)")

# 2. Load 100k CSV into DuckDB & Run 5 Analytical SQL Queries (Benchmarked vs. Pandas)
con = duckdb.connect(database=':memory:')
con.execute(f"CREATE OR REPLACE TABLE indian_biz AS SELECT * FROM read_csv_auto('{large_csv}')")

df_pd = pd.read_csv(large_csv)

sql_queries = {
    "Q1_Total_And_Avg_Revenue": """
        SELECT COUNT(*) AS total_rows,
               ROUND(SUM(annual_revenue_in_cr), 2) AS total_rev_cr,
               ROUND(AVG(annual_revenue_in_cr), 2) AS avg_rev_cr
        FROM indian_biz
    """,
    "Q2_Revenue_By_Sector": """
        SELECT sector,
               COUNT(*) AS row_count,
               ROUND(SUM(annual_revenue_in_cr), 2) AS total_rev_cr,
               ROUND(AVG(employees), 1) AS avg_employees
        FROM indian_biz
        GROUP BY sector
        ORDER BY total_rev_cr DESC
    """,
    "Q3_State_And_Quarter_Summary": """
        SELECT state,
               quarter,
               ROUND(SUM(annual_revenue_in_cr), 2) AS rev_cr
        FROM indian_biz
        GROUP BY state, quarter
        ORDER BY rev_cr DESC
        LIMIT 10
    """,
    "Q4_Productivity_Efficiency_Ratio": """
        SELECT company_name,
               sector,
               ROUND(AVG(annual_revenue_in_cr / NULLIF(employees, 0)), 4) AS avg_rev_per_emp_cr
        FROM indian_biz
        GROUP BY company_name, sector
        ORDER BY avg_rev_per_emp_cr DESC
    """,
    "Q5_High_Revenue_Filter": """
        SELECT sector,
               COUNT(*) AS high_rev_records,
               ROUND(AVG(annual_revenue_in_cr), 2) AS avg_high_rev_cr
        FROM indian_biz
        WHERE annual_revenue_in_cr >= 120.0
        GROUP BY sector
        ORDER BY high_rev_records DESC
    """
}

def run_pandas_equivalent(query_key, d):
    if query_key == "Q1_Total_And_Avg_Revenue":
        return pd.DataFrame({
            "total_rows": [len(d)],
            "total_rev_cr": [round(d["annual_revenue_in_cr"].sum(), 2)],
            "avg_rev_cr": [round(d["annual_revenue_in_cr"].mean(), 2)]
        })
    elif query_key == "Q2_Revenue_By_Sector":
        return (
            d.groupby("sector", as_index=False)
             .agg(row_count=("annual_revenue_in_cr", "count"),
                  total_rev_cr=("annual_revenue_in_cr", "sum"),
                  avg_employees=("employees", "mean"))
             .assign(total_rev_cr=lambda x: x["total_rev_cr"].round(2),
                     avg_employees=lambda x: x["avg_employees"].round(1))
             .sort_values("total_rev_cr", ascending=False)
        )
    elif query_key == "Q3_State_And_Quarter_Summary":
        return (
            d.groupby(["state", "quarter"], as_index=False)["annual_revenue_in_cr"]
             .sum()
             .rename(columns={"annual_revenue_in_cr": "rev_cr"})
             .assign(rev_cr=lambda x: x["rev_cr"].round(2))
             .sort_values("rev_cr", ascending=False)
             .head(10)
        )
    elif query_key == "Q4_Productivity_Efficiency_Ratio":
        temp = d.assign(rev_per_emp=d["annual_revenue_in_cr"] / d["employees"])
        return (
            temp.groupby(["company_name", "sector"], as_index=False)["rev_per_emp"]
                .mean()
                .rename(columns={"rev_per_emp": "avg_rev_per_emp_cr"})
                .assign(avg_rev_per_emp_cr=lambda x: x["avg_rev_per_emp_cr"].round(4))
                .sort_values("avg_rev_per_emp_cr", ascending=False)
        )
    else:
        filtered = d[d["annual_revenue_in_cr"] >= 120.0]
        return (
            filtered.groupby("sector", as_index=False)
                    .agg(high_rev_records=("annual_revenue_in_cr", "count"),
                         avg_high_rev_cr=("annual_revenue_in_cr", "mean"))
                    .assign(avg_high_rev_cr=lambda x: x["avg_high_rev_cr"].round(2))
                    .sort_values("high_rev_records", ascending=False)
        )

print("\n=== DUCKDB VS. PANDAS BENCHMARK (5 QUERIES ON 100K ROWS) ===")
for key, sql in sql_queries.items():
    t0 = time.perf_counter()
    res_duck = con.execute(sql).df()
    duck_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    res_pd = run_pandas_equivalent(key, df_pd)
    pd_ms = (time.perf_counter() - t1) * 1000

    print(f"{key:34s} | DuckDB: {duck_ms:6.2f} ms | Pandas: {pd_ms:6.2f} ms")

# 3. Load Same Dataset into Polars & Run Same Operations (Compare Speed & Syntax)
t_pl_read = time.perf_counter()
df_pl = pl.read_csv(large_csv)
pl_read_ms = (time.perf_counter() - t_pl_read) * 1000

t_pl_op = time.perf_counter()
pl_sector_summary = (
    df_pl.group_by("sector")
         .agg([
             pl.len().alias("row_count"),
             pl.col("annual_revenue_in_cr").sum().round(2).alias("total_rev_cr"),
             pl.col("employees").mean().round(1).alias("avg_employees")
         ])
         .sort("total_rev_cr", descending=True)
)
pl_op_ms = (time.perf_counter() - t_pl_op) * 1000

print("\n=== POLARS EXECUTION & SYNTAX COMPARISON ===")
print(f"Polars CSV Read: {pl_read_ms:.2f} ms | GroupBy + Agg + Sort: {pl_op_ms:.2f} ms")
print(pl_sector_summary)
print("\nSyntax Note:")
print("  - DuckDB uses declarative SQL (`SELECT ... GROUP BY ... ORDER BY ...`).")
print("  - Polars uses expression-based DataFrame chaining (`pl.col(...).sum().over(...)` / `.group_by(...).agg(...)`).")
print("  - Pandas uses index-aligned imperative methods (`df.groupby(...).agg(...)`).")