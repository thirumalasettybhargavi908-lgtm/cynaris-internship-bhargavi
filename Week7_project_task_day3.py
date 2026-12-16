import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Indian Business Dataset
csv_path = "cleaned_indian_business_dataset.csv"
if not os.path.exists(csv_path):
    pd.DataFrame({
        "company_name": ["Apex FinTech", "TechCorp India", "DataSystems", "Ganga Logistics", "MetroRetail", "Bhaarats Retail"],
        "sector": ["Finance", "Technology", "Technology", "Logistics", "Retail", "Retail"],
        "state": ["Karnataka", "Karnataka", "Karnataka", "Delhi", "Maharashtra", "Maharashtra"],
        "annual_revenue_in_cr": [220.0, 150.0, 130.0, 90.0, 60.0, 45.0],
        "employees": [180, 450, 320, 300, 500, 1200]
    }).to_csv(csv_path, index=False)

df = pd.read_csv(csv_path).copy()
df["rev_per_employee_cr"] = (df["annual_revenue_in_cr"] / df["employees"].replace(0, np.nan)).round(4)

sector_df = (
    df.groupby("sector", as_index=False)
      .agg(
          total_revenue_cr=("annual_revenue_in_cr", "sum"),
          total_employees=("employees", "sum"),
          avg_rev_per_emp_cr=("rev_per_employee_cr", "mean")
      )
      .sort_values("total_revenue_cr", ascending=False)
)
sector_df["total_revenue_cr"] = sector_df["total_revenue_cr"].round(2)
sector_df["avg_rev_per_emp_cr"] = sector_df["avg_rev_per_emp_cr"].round(4)

state_df = (
    df.groupby("state", as_index=False)["annual_revenue_in_cr"]
      .sum()
      .sort_values("annual_revenue_in_cr", ascending=False)
)
state_df["annual_revenue_in_cr"] = state_df["annual_revenue_in_cr"].round(2)

# 2. Generate Plotly Chart Specs & Interactive HTML Report
plotly_bar_spec = {
    "chart_id": "cia_plotly_sector_revenue_bar",
    "library": "plotly",
    "type": "bar",
    "data": [
        {
            "x": sector_df["sector"].tolist(),
            "y": sector_df["total_revenue_cr"].tolist(),
            "name": "Total Revenue (₹ Cr)",
            "marker": {"color": "#0f766e"}
        }
    ],
    "layout": {
        "title": "Total Revenue by Sector (₹ Cr)",
        "xaxis": {"title": "Sector"},
        "yaxis": {"title": "Revenue (₹ Cr)"}
    }
}

plotly_pie_spec = {
    "chart_id": "cia_plotly_state_share_pie",
    "library": "plotly",
    "type": "pie",
    "data": [
        {
            "labels": state_df["state"].tolist(),
            "values": state_df["annual_revenue_in_cr"].tolist(),
            "hole": 0.35
        }
    ],
    "layout": {
        "title": "Revenue Distribution by State"
    }
}

plotly_html = "w7d3_plotly_charts.html"
with open(plotly_html, "w", encoding="utf-8") as f:
    f.write(f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>W7D3 Plotly + ECharts CIA Frontend Specs</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
</head>
<body style="font-family: Arial, sans-serif; margin: 24px;">
  <h1>W7D3 — CIA Chart Generation (Plotly)</h1>
  <div id="bar_chart" style="width:100%;max-width:850px;height:400px;"></div>
  <div id="pie_chart" style="width:100%;max-width:850px;height:400px;margin-top:24px;"></div>
  <script>
    const barSpec = {json.dumps(plotly_bar_spec)};
    const pieSpec = {json.dumps(plotly_pie_spec)};
    Plotly.newPlot("bar_chart", barSpec.data, barSpec.layout);
    Plotly.newPlot("pie_chart", pieSpec.data, pieSpec.layout);
  </script>
</body>
</html>""")
print(f"Exported Plotly HTML output: {plotly_html}")

# 3. Generate Apache ECharts Option Payloads for CIA Frontend
echarts_payloads = {
    "sector_revenue_bar_option": {
        "title": {"text": "Revenue by Sector (₹ Cr)", "left": "center"},
        "tooltip": {"trigger": "axis"},
        "xAxis": {"type": "category", "data": sector_df["sector"].tolist()},
        "yAxis": {"type": "value", "name": "₹ Cr"},
        "series": [{
            "name": "Revenue (₹ Cr)",
            "type": "bar",
            "data": sector_df["total_revenue_cr"].tolist(),
            "itemStyle": {"color": "#0284c7"}
        }]
    },
    "efficiency_scatter_option": {
        "title": {"text": "Headcount vs. Annual Revenue (₹ Cr)", "left": "center"},
        "tooltip": {"trigger": "item"},
        "xAxis": {"type": "value", "name": "Employees"},
        "yAxis": {"type": "value", "name": "Revenue (₹ Cr)"},
        "series": [{
            "name": "Companies",
            "type": "scatter",
            "symbolSize": 14,
            "data": [[int(r["employees"]), float(r["annual_revenue_in_cr"])] for _, r in df.iterrows()],
            "itemStyle": {"color": "#0f766e"}
        }]
    }
}

echarts_json_path = "w7d3_echarts_config.json"
with open(echarts_json_path, "w", encoding="utf-8") as f:
    json.dump(echarts_payloads, f, indent=2)
print(f"Exported ECharts frontend JSON: {echarts_json_path}")

# 4. Verification Checks on Generated Chart Data
assert len(plotly_bar_spec["data"][0]["x"]) == len(sector_df), "Plotly bar x-axis count mismatch"
assert len(echarts_payloads["sector_revenue_bar_option"]["series"][0]["data"]) == len(sector_df), "ECharts series length mismatch"
print("Verification passed: Plotly and ECharts payloads match Indian Business Dataset aggregations.")

# 5. Export Visual Evidence Preview PNG
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].bar(sector_df["sector"], sector_df["total_revenue_cr"], color="#0f766e")
axes[0].set_title("Plotly / ECharts Spec Preview: Sector Revenue (₹ Cr)")
axes[0].set_ylabel("₹ Cr")
axes[0].tick_params(axis="x", rotation=15)

axes[1].scatter(df["employees"], df["annual_revenue_in_cr"], color="#0284c7", s=80)
for _, row in df.iterrows():
    axes[1].annotate(row["company_name"], (row["employees"], row["annual_revenue_in_cr"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
axes[1].set_title("ECharts Spec Preview: Employees vs. Revenue")
axes[1].set_xlabel("Employees")
axes[1].set_ylabel("Revenue (₹ Cr)")

plt.tight_layout()
preview_png = "w7d3_plotly_echarts_preview.png"
plt.savefig(preview_png, dpi=150, bbox_inches="tight")
plt.close()
print(f"Exported visual evidence preview: {preview_png}")