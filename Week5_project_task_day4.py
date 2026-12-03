import os
import time
import pandas as pd
import numpy as np
import duckdb
import polars as pl
import warnings
warnings.filterwarnings('ignore')

# 1. Load Indian Business Dataset & Ensure 100,000-Row CSV Exists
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

# 2. Load 100k CSV into DuckDB & Run 5 Analytical SQL Queries (Benchmarked vs. Pandas)
con = duckdb.connect(database=':memory:')
con.execute(f"CREATE OR REPLACE TABLE indian_biz_w5d4 AS SELECT * FROM read_csv_auto('{large_csv}')")
df_pd = pd.read_csv(large_csv)

sql_queries = {
    "Q1_Revenue_Summary": """
        SELECT COUNT(*) AS total_rows,
               ROUND(SUM(annual_revenue_in_cr), 2) AS total_rev_cr,
               ROUND(AVG(annual_revenue_in_cr), 2) AS avg_rev_cr
        FROM indian_biz_w5d4
    """,
    "Q2_Sector_Rollup": """
        SELECT sector,
               COUNT(*) AS records,
               ROUND(SUM(annual_revenue_in_cr), 2) AS total_rev_cr,
               ROUND(AVG(employees), 1) AS avg_employees
        FROM indian_biz_w5d4
        GROUP BY sector
        ORDER BY total_rev_cr DESC
    """,
    "Q3_State_Quarter_Top10": """
        SELECT state,
               quarter,
               ROUND(SUM(annual_revenue_in_cr), 2) AS rev_cr
        FROM indian_biz_w5d4
        GROUP BY state, quarter
        ORDER BY rev_cr DESC
        LIMIT 10
    """,
    "Q4_Productivity_By_Company": """
        SELECT company_name,
               sector,
               ROUND(AVG(annual_revenue_in_cr / NULLIF(employees, 0)), 4) AS rev_per_emp_cr
        FROM indian_biz_w5d4
        GROUP BY company_name, sector
        ORDER BY rev_per_emp_cr DESC
    """,
    "Q5_High_Revenue_Segment": """
        SELECT sector,
               COUNT(*) AS high_rev_rows,
               ROUND(AVG(annual_revenue_in_cr), 2) AS avg_rev_cr
        FROM indian_biz_w5d4
        WHERE annual_revenue_in_cr >= 120.0
        GROUP BY sector
        ORDER BY high_rev_rows DESC
    """
}

def run_pandas_op(key, d):
    if key == "Q1_Revenue_Summary":
        return pd.DataFrame({
            "total_rows": [len(d)],
            "total_rev_cr": [round(d["annual_revenue_in_cr"].sum(), 2)],
            "avg_rev_cr": [round(d["annual_revenue_in_cr"].mean(), 2)]
        })
    elif key == "Q2_Sector_Rollup":
        return (
            d.groupby("sector", as_index=False)
             .agg(records=("annual_revenue_in_cr", "count"),
                  total_rev_cr=("annual_revenue_in_cr", "sum"),
                  avg_employees=("employees", "mean"))
             .assign(total_rev_cr=lambda x: x["total_rev_cr"].round(2),
                     avg_employees=lambda x: x["avg_employees"].round(1))
             .sort_values("total_rev_cr", ascending=False)
        )
    elif key == "Q3_State_Quarter_Top10":
        return (
            d.groupby(["state", "quarter"], as_index=False)["annual_revenue_in_cr"]
             .sum()
             .rename(columns={"annual_revenue_in_cr": "rev_cr"})
             .assign(rev_cr=lambda x: x["rev_cr"].round(2))
             .sort_values("rev_cr", ascending=False)
             .head(10)
        )
    elif key == "Q4_Productivity_By_Company":
        return (
            d.assign(rev_per_emp=d["annual_revenue_in_cr"] / d["employees"])
             .groupby(["company_name", "sector"], as_index=False)["rev_per_emp"]
             .mean()
             .rename(columns={"rev_per_emp": "rev_per_emp_cr"})
             .assign(rev_per_emp_cr=lambda x: x["rev_per_emp_cr"].round(4))
             .sort_values("rev_per_emp_cr", ascending=False)
        )
    else:
        return (
            d[d["annual_revenue_in_cr"] >= 120.0]
             .groupby("sector", as_index=False)
             .agg(high_rev_rows=("annual_revenue_in_cr", "count"),
                  avg_rev_cr=("annual_revenue_in_cr", "mean"))
             .assign(avg_rev_cr=lambda x: x["avg_rev_cr"].round(2))
             .sort_values("high_rev_rows", ascending=False)
        )

print("=== DUCKDB VS. PANDAS BENCHMARK (5 QUERIES ON 100K ROWS) ===")
for key, sql in sql_queries.items():
    t0 = time.perf_counter()
    _ = con.execute(sql).df()
    duck_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    _ = run_pandas_op(key, df_pd)
    pd_ms = (time.perf_counter() - t1) * 1000

    print(f"{key:28s} | DuckDB: {duck_ms:6.2f} ms | Pandas: {pd_ms:6.2f} ms")

# 3. Polars Operations (Eager + Lazy Expressions & Window Functions)
t_read = time.perf_counter()
df_pl = pl.read_csv(large_csv)
read_ms = (time.perf_counter() - t_read) * 1000

t_pl = time.perf_counter()
pl_summary = (
    df_pl.lazy()
         .with_columns([
             (pl.col("annual_revenue_in_cr") / pl.col("employees")).alias("rev_per_emp_cr"),
             pl.col("annual_revenue_in_cr").mean().over("sector").round(2).alias("sector_avg_rev_cr")
         ])
         .group_by("sector")
         .agg([
             pl.len().alias("records"),
             pl.col("annual_revenue_in_cr").sum().round(2).alias("total_rev_cr"),
             pl.col("rev_per_emp_cr").mean().round(4).alias("avg_rev_per_emp_cr"),
             pl.col("sector_avg_rev_cr").first()
         ])
         .sort("total_rev_cr", descending=True)
         .collect()
)
pl_ms = (time.perf_counter() - t_pl) * 1000

print("\n=== POLARS HIGH-PERFORMANCE OPERATIONS ===")
print(f"Polars Read: {read_ms:.2f} ms | Lazy Filter/Window/GroupBy: {pl_ms:.2f} ms")
print(pl_summary)