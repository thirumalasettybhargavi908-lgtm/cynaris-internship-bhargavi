import os
import re
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load Indian Business Dataset & Sync SQLite Database
base_csv = "cleaned_indian_business_dataset.csv"
if not os.path.exists(base_csv):
    pd.DataFrame({
        "company_name": ["Apex FinTech", "TechCorp India", "DataSystems", "Ganga Logistics", "MetroRetail", "Bhaarats Retail"],
        "sector": ["Finance", "Technology", "Technology", "Logistics", "Retail", "Retail"],
        "state": ["Karnataka", "Karnataka", "Karnataka", "Delhi", "Maharashtra", "Maharashtra"],
        "annual_revenue_in_cr": [220.0, 150.0, 130.0, 90.0, 60.0, 45.0],
        "employees": [180, 450, 320, 300, 500, 1200]
    }).to_csv(base_csv, index=False)

df = pd.read_csv(base_csv)
df.columns = [re.sub(r"[^a-zA-Z0-9_]", "_", c.strip().lower()) for c in df.columns]

db_path = "indian_business.db"
table_name = "indian_businesses"
with sqlite3.connect(db_path) as conn:
    df.to_sql(table_name, conn, if_exists="replace", index=False)

def query_db(sql: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)

# 2. SQL Results for the 5 Required Superset Chart Types
# Chart 1 (Metric): Total Annual Revenue (₹ Cr)
metric_df = query_db(f"""
    SELECT ROUND(SUM(annual_revenue_in_cr), 2) AS total_revenue_cr,
           COUNT(*) AS total_companies,
           ROUND(AVG(annual_revenue_in_cr * 1.0 / NULLIF(employees, 0)), 4) AS avg_rev_per_emp_cr
    FROM {table_name};
""")

# Chart 2 (Bar): Revenue by Sector (Sorted Descending)
bar_df = query_db(f"""
    SELECT sector,
           ROUND(SUM(annual_revenue_in_cr), 2) AS total_revenue_cr,
           ROUND(AVG(annual_revenue_in_cr * 1.0 / NULLIF(employees, 0)), 4) AS avg_rev_per_emp_cr
    FROM {table_name}
    GROUP BY sector
    ORDER BY total_revenue_cr DESC;
""")

# Chart 3 (Pie): Revenue Share (%) by State
pie_df = query_db(f"""
    SELECT state,
           ROUND(SUM(annual_revenue_in_cr), 2) AS state_revenue_cr
    FROM {table_name}
    GROUP BY state
    ORDER BY state_revenue_cr DESC;
""")

# Chart 4 (Line): Cumulative Revenue Trajectory Ranked Across Companies
line_df = query_db(f"""
    SELECT company_name,
           annual_revenue_in_cr,
           ROUND(SUM(annual_revenue_in_cr) OVER (ORDER BY annual_revenue_in_cr DESC), 2) AS cumulative_revenue_cr
    FROM {table_name}
    ORDER BY annual_revenue_in_cr DESC;
""")

# Chart 5 (Table): Company Breakdown with Feedback Improvement (Revenue + Efficiency Tier)
table_out_df = query_db(f"""
    SELECT company_name,
           sector,
           state,
           annual_revenue_in_cr,
           employees,
           ROUND(annual_revenue_in_cr * 1.0 / NULLIF(employees, 0), 4) AS rev_per_emp_cr,
           CASE
               WHEN annual_revenue_in_cr >= 150 THEN 'Enterprise'
               WHEN annual_revenue_in_cr >= 75 THEN 'Mid-Market'
               ELSE 'Emerging'
           END AS scale_tier
    FROM {table_name}
    ORDER BY annual_revenue_in_cr DESC;
""")

print("=== 1. METRIC SQL OUTPUT ===")
print(metric_df.to_string(index=False))

print("\n=== 2. BAR SQL OUTPUT (SECTOR REVENUE + EFFICIENCY) ===")
print(bar_df.to_string(index=False))

print("\n=== 3. PIE SQL OUTPUT (STATE REVENUE) ===")
print(pie_df.to_string(index=False))

print("\n=== 4. LINE SQL OUTPUT (CUMULATIVE REVENUE) ===")
print(line_df.to_string(index=False))

print("\n=== 5. TABLE SQL OUTPUT (WITH COLLEAGUE FEEDBACK IMPROVEMENT) ===")
print(table_out_df.to_string(index=False))

# 3. Export Dashboard PNG (5-Chart Layout)
fig = plt.figure(figsize=(14, 9))
gs = fig.add_gridspec(3, 2, height_ratios=[0.65, 1.2, 1.35], hspace=0.45, wspace=0.28)

# Big Number / Metric Panel
ax_metric = fig.add_subplot(gs[0, :])
ax_metric.axis("off")
total_rev = metric_df.loc[0, "total_revenue_cr"]
total_co = int(metric_df.loc[0, "total_companies"])
avg_eff = metric_df.loc[0, "avg_rev_per_emp_cr"]
ax_metric.text(
    0.5, 0.55,
    f"Total Revenue: ₹{total_rev:.2f} Cr   |   Companies Tracked: {total_co}   |   Avg Efficiency: ₹{avg_eff:.4f} Cr/Emp",
    ha="center", va="center", fontsize=14, fontweight="bold", color="#0f766e",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0fdfa", edgecolor="#0f766e", linewidth=1.5)
)
ax_metric.set_title("Superset BI Dashboard — Indian Business Dataset (Post-Feedback v2)", fontsize=15, fontweight="bold", pad=10)

# Bar Chart
ax_bar = fig.add_subplot(gs[1, 0])
ax_bar.bar(bar_df["sector"], bar_df["total_revenue_cr"], color="#0284c7")
ax_bar.set_title("Bar: Revenue by Sector (₹ Cr)")
ax_bar.set_ylabel("₹ Cr")
ax_bar.tick_params(axis="x", rotation=15)

# Pie Chart
ax_pie = fig.add_subplot(gs[1, 1])
ax_pie.pie(
    pie_df["state_revenue_cr"],
    labels=pie_df["state"],
    autopct="%1.1f%%",
    startangle=140,
    colors=["#0f766e", "#0284c7", "#f59e0b"]
)
ax_pie.set_title("Pie: Revenue Share by State")

# Line Chart
ax_line = fig.add_subplot(gs[2, 0])
ax_line.plot(line_df["company_name"], line_df["cumulative_revenue_cr"], marker="o", color="#0d9488", linewidth=2)
ax_line.set_title("Line: Cumulative Revenue Across Ranked Companies (₹ Cr)")
ax_line.set_ylabel("Cumulative ₹ Cr")
ax_line.tick_params(axis="x", rotation=20)

# Table Chart
ax_tbl = fig.add_subplot(gs[2, 1])
ax_tbl.axis("off")
tbl_cols = ["company_name", "annual_revenue_in_cr", "rev_per_emp_cr", "scale_tier"]
tbl_data = table_out_df[tbl_cols].values.tolist()
tbl = ax_tbl.table(
    cellText=tbl_data,
    colLabels=["Company", "Rev (Cr)", "Cr/Emp", "Tier"],
    loc="center",
    cellLoc="center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1.0, 1.3)
ax_tbl.set_title("Table: Company Revenue, Efficiency & Tier", pad=6)

png_out = "superset_bi_dashboard_w6d3.png"
plt.savefig(png_out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nExported dashboard image: {png_out}")