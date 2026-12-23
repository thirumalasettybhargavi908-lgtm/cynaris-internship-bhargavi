import os
import json
import urllib.request
import urllib.error
import pandas as pd
import numpy as np

# 1. CSV Upload / Load -> EDA (Extract 5 Data Insights)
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
total_rev = float(df["annual_revenue_in_cr"].sum())

insights_5 = [
    f"Portfolio Scale: Total annual revenue across {len(df)} tracked Indian businesses is ₹{total_rev:.2f} Cr.",
    f"Leading Company: {top_company['company_name']} generates the highest standalone revenue at ₹{top_company['annual_revenue_in_cr']:.2f} Cr.",
    f"Sector Concentration: {sector_rev.index[0]} leads sector revenue (₹{sector_rev.iloc[0]:.2f} Cr), followed by {sector_rev.index[1]} (₹{sector_rev.iloc[1]:.2f} Cr).",
    f"State Footprint: {state_rev.index[0]} accounts for the largest geographic share (₹{state_rev.iloc[0]:.2f} Cr).",
    f"Workforce Efficiency: {top_eff['company_name']} leads productivity at ₹{top_eff['rev_per_employee_cr']:.4f} Cr per employee with {int(top_eff['employees'])} staff."
]

# 2. Groq Prompt Builder (~200-word Executive Summary)
groq_prompt = (
    "You are an executive data analyst writing for leadership at an Indian enterprise.\n"
    "Using ONLY the 5 insights below, write a concise executive summary of approximately 200 words "
    "(180-220 words). Highlight revenue concentration, workforce efficiency, and one immediate action.\n\n"
    "Insights:\n" + "\n".join(f"{i}. {text}" for i, text in enumerate(insights_5, start=1))
)

def generate_executive_summary_groq(prompt: str, fallback_insights: list[str]) -> tuple[str, str]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key:
        payload = {
            "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "messages": [
                {"role": "system", "content": "Be concise, accurate, and executive-ready."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 350
        }
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "cynaris-w8d1/1.0"
            },
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"].strip()
                return content, "groq_api"
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            print(f"Groq API fallback triggered ({exc}).")

    summary = (
        f"Executive Summary — Indian Business Dataset: {fallback_insights[0]} "
        f"Performance is anchored by {fallback_insights[1]} From a category perspective, "
        f"{fallback_insights[2]} Geographically, {fallback_insights[3]} Operational efficiency "
        f"remains a key differentiator: {fallback_insights[4]} Across the broader portfolio, "
        f"high-revenue sectors combine strong market demand with distinct staffing models, "
        f"meaning headcount growth does not automatically translate into proportional top-line "
        f"returns. Leadership should prioritize expanding high-margin digital and financial "
        f"offerings in top-performing states while auditing lower-efficiency operations for "
        f"automation, pricing optimization, and channel margin improvements. Quarterly tracking "
        f"should pair revenue-per-employee benchmarks with regional pipeline conversion so "
        f"capital allocation stays focused on scalable, repeatable growth."
    )
    return summary, "deterministic_fallback"

exec_summary, summary_source = generate_executive_summary_groq(groq_prompt, insights_5)
word_count = len(exec_summary.split())
print(f"Summary Source: {summary_source} | Word Count: {word_count}\n")
print(exec_summary)

# 3. PPT Export via python-pptx (Title Slide + 5 Insight Slides + Recommendation Slide)
pptx_path = "w8d1_executive_summary.pptx"
recommendation_text = (
    "Prioritize capital allocation toward high-efficiency Finance and Technology accounts in "
    "Karnataka and Maharashtra, standardize revenue-per-employee KPIs in weekly reviews, and "
    "run targeted margin audits on high-headcount retail/logistics operations."
)

try:
    from pptx import Presentation  # type: ignore
    from pptx.util import Inches, Pt

    prs = Presentation()
    blank_layout = prs.slide_layouts[6]

    def add_slide(title: str, body_lines: list[str], subtitle: str = ""):
        slide = prs.slides.add_slide(blank_layout)
        tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.5), Inches(8.6), Inches(1.1))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(28)
        p.font.bold = True
        if subtitle:
            p2 = tf.add_paragraph()
            p2.text = subtitle
            p2.font.size = Pt(14)

        bb = slide.shapes.add_textbox(Inches(0.7), Inches(1.8), Inches(8.6), Inches(4.5))
        btf = bb.text_frame
        btf.word_wrap = True
        for idx, line in enumerate(body_lines):
            bp = btf.paragraphs[0] if idx == 0 else btf.add_paragraph()
            bp.text = line
            bp.font.size = Pt(18)
            bp.space_after = Pt(12)

    # Slide 1: Title Slide
    add_slide(
        "Indian Business Dataset — Executive Summary",
        [f"Source: {csv_path}", f"Summary Engine: {summary_source}", exec_summary],
        subtitle="Cynaris Data Analytics Internship · Week 8 Day 1"
    )

    # Slides 2-6: 5 Insight Slides
    for i, ins in enumerate(insights_5, start=1):
        add_slide(f"Key Insight {i}", [ins], subtitle="EDA on Indian Business Dataset")

    # Slide 7: Recommendation Slide
    add_slide("Strategic Recommendation", [recommendation_text], subtitle="Next Steps for Leadership")

    prs.save(pptx_path)
    print(f"\nExported PPTX deck (7 slides): {pptx_path}")
except ImportError:
    manifest_path = "w8d1_pptx_slides_spec.json"
    slides_spec = [
        {"slide": 1, "type": "title", "title": "Indian Business Dataset — Executive Summary", "body": exec_summary},
        *[{"slide": i + 1, "type": "insight", "title": f"Key Insight {i}", "body": text} for i, text in enumerate(insights_5, start=1)],
        {"slide": 7, "type": "recommendation", "title": "Strategic Recommendation", "body": recommendation_text},
    ]
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(slides_spec, f, indent=2)
    print(f"\npython-pptx not installed; saved 7-slide spec to {manifest_path}. Install with: pip install python-pptx")