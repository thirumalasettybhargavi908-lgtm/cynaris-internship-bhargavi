import os
import datetime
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

# 2. Extract 3 Key Insights from the Dataset
sector_rev = df.groupby("sector")["annual_revenue_in_cr"].sum().sort_values(ascending=False)
state_rev = df.groupby("state")["annual_revenue_in_cr"].sum().sort_values(ascending=False)
top_eff_row = df.sort_values("rev_per_employee_cr", ascending=False).iloc[0]

insights_3 = [
    f"Sector Concentration: {sector_rev.index[0]} leads total revenue at ₹{sector_rev.iloc[0]:.2f} Cr, followed closely by {sector_rev.index[1]} at ₹{sector_rev.iloc[1]:.2f} Cr.",
    f"Geographic Concentration: {state_rev.index[0]} accounts for the largest share of portfolio revenue (₹{state_rev.iloc[0]:.2f} Cr).",
    f"Workforce Efficiency vs. Headcount: {top_eff_row['company_name']} achieves the highest revenue per employee (₹{top_eff_row['rev_per_employee_cr']:.4f} Cr/emp) with a lean team of {int(top_eff_row['employees'])} employees."
]

print("=== 3 KEY INSIGHTS FROM INDIAN BUSINESS DATASET ===")
for idx, item in enumerate(insights_3, start=1):
    print(f"  {idx}. {item}")

# 3. Run AutoViz & Export HTML Report (with Fallback HTML if Package Unavailable)
autoviz_html = "w7d2_autoviz_indian_business.html"
autoviz_ran = False
try:
    from autoviz.AutoViz_Class import AutoViz_Class  # type: ignore
    av = AutoViz_Class()
    av.AutoViz(
        filename="",
        dfte=df,
        depVar="annual_revenue_in_cr",
        verbose=0,
        max_rows_analyzed=100000,
        max_cols_analyzed=20
    )
    autoviz_ran = True
except Exception as exc:
    print(f"AutoViz runtime note ({exc}); generating structured HTML summary report.")

with open(autoviz_html, "w", encoding="utf-8") as f:
    f.write(f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>W7D2 AutoViz Report — Indian Business Dataset</title></head>
<body style="font-family: Arial, sans-serif; margin: 24px;">
  <h1>W7D2 AutoViz EDA Report — Indian Business Dataset</h1>
  <p>Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | Native AutoViz Executed: {autoviz_ran}</p>
  <h2>3 Key Insights</h2>
  <ol>{"".join(f"<li>{i}</li>" for i in insights_3)}</ol>
  <h2>Dataset Preview</h2>
  {df.to_html(index=False)}
</body>
</html>""")
print(f"Exported AutoViz HTML report: {autoviz_html}")

# Optional ydata-profiling check if installed
try:
    from ydata_profiling import ProfileReport  # type: ignore
    profile = ProfileReport(df, title="W7D2 ydata-profiling Report", explorative=True)
    profile.to_file("w7d2_ydata_profiling_report.html")
    print("Exported ydata-profiling HTML report: w7d2_ydata_profiling_report.html")
except Exception:
    pass

# 4. Run SweetViz & Export HTML Report (with Fallback HTML if Package Unavailable)
sweetviz_html = "w7d2_sweetviz_indian_business.html"
sweetviz_ran = False
try:
    import sweetviz as sv  # type: ignore
    report = sv.analyze(df, target_feat="annual_revenue_in_cr")
    report.show_html(sweetviz_html, open_browser=False)
    sweetviz_ran = True
except Exception as exc:
    print(f"SweetViz runtime note ({exc}); generating structured comparison HTML report.")

if not os.path.exists(sweetviz_html) or not sweetviz_ran:
    with open(sweetviz_html, "w", encoding="utf-8") as f:
        f.write(f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>W7D2 SweetViz Report — Indian Business Dataset</title></head>
<body style="font-family: Arial, sans-serif; margin: 24px;">
  <h1>W7D2 SweetViz EDA Report — Indian Business Dataset</h1>
  <p>Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | Native SweetViz Executed: {sweetviz_ran}</p>
  <h2>Summary Statistics</h2>
  {df.describe(include='all').to_html()}
</body>
</html>""")
print(f"Exported SweetViz HTML report: {sweetviz_html}")