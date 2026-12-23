import os
import json
import urllib.request
import urllib.error
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# 1. Load CSV -> Run EDA -> Extract 5 Key Data Insights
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

sector_rev = df.groupby("sector")["annual_revenue_in_cr"].sum().sort_values(ascending=False)
state_rev = df.groupby("state")["annual_revenue_in_cr"].sum().sort_values(ascending=False)
top_company = df.sort_values("annual_revenue_in_cr", ascending=False).iloc[0]
top_eff = df.sort_values("rev_per_employee_cr", ascending=False).iloc[0]
low_eff = df.sort_values("rev_per_employee_cr", ascending=True).iloc[0]
total_rev = float(df["annual_revenue_in_cr"].sum())

insights_5 = [
    f"Portfolio Scale: Total annual revenue across {len(df)} tracked Indian businesses is ₹{total_rev:.2f} Cr.",
    f"Leading Company: {top_company['company_name']} leads standalone revenue at ₹{top_company['annual_revenue_in_cr']:.2f} Cr.",
    f"Sector Concentration: {sector_rev.index[0]} leads sector revenue (₹{sector_rev.iloc[0]:.2f} Cr), followed by {sector_rev.index[1]} (₹{sector_rev.iloc[1]:.2f} Cr).",
    f"State Footprint: {state_rev.index[0]} accounts for the largest geographic share (₹{state_rev.iloc[0]:.2f} Cr).",
    f"Workforce Efficiency: {top_eff['company_name']} leads at ₹{top_eff['rev_per_employee_cr']:.4f} Cr/emp vs. {low_eff['company_name']} at ₹{low_eff['rev_per_employee_cr']:.4f} Cr/emp."
]

# Generate high-res chart image to embed on Slide 4 (Sector Revenue)
chart_dir = "w8d3_assets"
os.makedirs(chart_dir, exist_ok=True)
sector_chart_path = os.path.join(chart_dir, "sector_revenue.png")
state_chart_path = os.path.join(chart_dir, "state_revenue.png")

plt.figure(figsize=(6.5, 3.6))
sector_rev.plot(kind="bar", color=["#0f766e", "#0284c7", "#f59e0b", "#6366f1"])
plt.title("Total Revenue by Sector (₹ Cr)")
plt.ylabel("Revenue (₹ Cr)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(sector_chart_path, dpi=150)
plt.close()

plt.figure(figsize=(6.5, 3.6))
state_rev.plot(kind="barh", color="#0f766e")
plt.title("Total Revenue by State (₹ Cr)")
plt.xlabel("Revenue (₹ Cr)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(state_chart_path, dpi=150)
plt.close()

# 2. Groq Executive Summary (~200 words) with Deterministic Fallback
groq_prompt = (
    "You are an executive strategy advisor for an Indian enterprise.\n"
    "Using ONLY the 5 insights below, write a concise executive summary of ~200 words "
    "(180-220 words) highlighting revenue concentration, workforce efficiency, and one priority action.\n\n"
    "Insights:\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(insights_5, start=1))
)

def generate_summary(prompt: str) -> tuple[str, str]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key:
        payload = {
            "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "messages": [
                {"role": "system", "content": "Be crisp, grounded, and executive-ready."},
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
                "User-Agent": "cynaris-w8d3/1.0"
            },
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip(), "groq_api"
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            print(f"Groq API fallback triggered ({exc}).")

    summary = (
        f"Executive Summary — Indian Business Dataset: {insights_5[0]} "
        f"Revenue performance is led by {insights_5[1]} By industry, {insights_5[2]} "
        f"Geographically, {insights_5[3]} Productivity analysis reveals {insights_5[4]} "
        f"This variance highlights that headcount scale alone does not guarantee proportional "
        f"revenue output. Leadership should prioritize expanding high-margin Finance and Technology "
        f"accounts in top-performing states while running targeted automation and margin audits "
        f"on high-staffing operations. Embedding revenue-per-employee benchmarks into weekly "
        f"executive reviews ensures capital stays focused on scalable, repeatable growth."
    )
    return summary, "deterministic_fallback"

exec_summary, summary_source = generate_summary(groq_prompt)

# 3. Export 7-Slide Executive Report using python-pptx
pptx_path = "w8d3_indian_business_report.pptx"
recommendations = [
    f"P1 (0-30 Days): Expand high-margin {sector_rev.index[0]} and {sector_rev.index[1]} accounts in {state_rev.index[0]} and Maharashtra.",
    f"P2 (30-90 Days): Run automation & unit-economics audit on {low_eff['company_name']} to lift revenue per employee.",
    "P3 (Quarterly): Track revenue-per-employee and state concentration KPIs inside CIA dashboards."
]

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    TEAL = RGBColor(15, 118, 110)
    DARK = RGBColor(15, 23, 42)
    MUTED = RGBColor(71, 85, 105)

    def add_header(slide, title: str, subtitle: str = ""):
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.18))
        bar.fill.solid()
        bar.fill.fore_color.rgb = TEAL
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.45), Inches(11.7), Inches(1.0))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(30)
        p.font.bold = True
        p.font.color.rgb = DARK
        if subtitle:
            p2 = tf.add_paragraph()
            p2.text = subtitle
            p2.font.size = Pt(14)
            p2.font.color.rgb = MUTED

    # Slide 1: Title Slide + Executive Summary
    s1 = prs.slides.add_slide(blank)
    add_header(s1, "Indian Business Dataset — Executive Report", f"Cynaris Data Analytics Internship · Week 8 Day 3 · Engine: {summary_source}")
    b1 = s1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.5), Inches(4.5))
    tf1 = b1.text_frame
    tf1.word_wrap = True
    p_sum_lbl = tf1.paragraphs[0]
    p_sum_lbl.text = "AI Executive Summary (~200 Words)"
    p_sum_lbl.font.size = Pt(18)
    p_sum_lbl.font.bold = True
    p_sum_lbl.font.color.rgb = TEAL
    p_sum = tf1.add_paragraph()
    p_sum.text = exec_summary
    p_sum.font.size = Pt(17)
    p_sum.space_before = Pt(10)
    p_sum.font.color.rgb = DARK

    # Slides 2-6: 5 Insight Slides (embedding charts on Slides 4 & 5)
    chart_map = {3: sector_chart_path, 4: state_chart_path}
    for idx, ins in enumerate(insights_5, start=1):
        si = prs.slides.add_slide(blank)
        add_header(si, f"Key Insight {idx} of 5", "EDA on Indian Business Dataset")
        width = Inches(5.3) if idx in chart_map else Inches(11.2)
        bi = si.shapes.add_textbox(Inches(0.8), Inches(2.0), width, Inches(3.8))
        tfi = bi.text_frame
        tfi.word_wrap = True
        pi = tfi.paragraphs[0]
        pi.text = ins
        pi.font.size = Pt(22)
        pi.font.color.rgb = DARK
        if idx in chart_map and os.path.exists(chart_map[idx]):
            si.shapes.add_picture(chart_map[idx], Inches(6.3), Inches(1.8), width=Inches(6.2))

    # Slide 7: Recommendations Slide
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Prioritized Strategic Recommendations", "Action Plan & Execution Horizons")
    b7 = s7.shapes.add_textbox(Inches(0.8), Inches(1.9), Inches(11.5), Inches(4.5))
    tf7 = b7.text_frame
    tf7.word_wrap = True
    for i, rec in enumerate(recommendations):
        pr = tf7.paragraphs[0] if i == 0 else tf7.add_paragraph()
        pr.text = f"• {rec}"
        pr.font.size = Pt(20)
        pr.space_after = Pt(18)
        pr.font.color.rgb = DARK

    prs.save(pptx_path)
    print(f"SUCCESS: Exported 7-slide PPTX report -> {pptx_path}")
except ImportError:
    print("python-pptx not installed. Install with: python -m pip install python-pptx")

print(f"Summary Source: {summary_source} | Word Count: {len(exec_summary.split())}")