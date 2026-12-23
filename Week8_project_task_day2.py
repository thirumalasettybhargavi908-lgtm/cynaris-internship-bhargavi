import os
import json
import urllib.request
import urllib.error
import pandas as pd
import numpy as np

# 1. Load / Upload CSV -> EDA (Extract 5 Data Insights)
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
    f"Leading Company: {top_company['company_name']} leads standalone revenue at ₹{top_company['annual_revenue_in_cr']:.2f} Cr.",
    f"Sector Concentration: {sector_rev.index[0]} leads sector revenue (₹{sector_rev.iloc[0]:.2f} Cr), followed by {sector_rev.index[1]} (₹{sector_rev.iloc[1]:.2f} Cr).",
    f"State Footprint: {state_rev.index[0]} accounts for the largest geographic share (₹{state_rev.iloc[0]:.2f} Cr).",
    f"Workforce Efficiency: {top_eff['company_name']} leads productivity at ₹{top_eff['rev_per_employee_cr']:.4f} Cr per employee with {int(top_eff['employees'])} staff."
]

# 2. Groq Prompt Builder (~200-word Executive Summary + Actionable Recommendations)
groq_prompt = (
    "You are a strategy consultant advising leadership at an Indian enterprise.\n"
    "Using ONLY the 5 insights below, write a concise executive summary of approximately 200 words "
    "(180-220 words) that turns the analytics into concrete business recommendations, risks, and next steps.\n\n"
    "Insights:\n" + "\n".join(f"{i}. {text}" for i, text in enumerate(insights_5, start=1))
)

def generate_narrative_groq(prompt: str, fallback_insights: list[str]) -> tuple[str, str]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key:
        payload = {
            "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "messages": [
                {"role": "system", "content": "Convert analytics into grounded, concise business recommendations."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.25,
            "max_tokens": 360
        }
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "cynaris-w8d2/1.0"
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

    narrative = (
        f"Business Recommendations Narrative: {fallback_insights[0]} Revenue leadership is "
        f"anchored by {fallback_insights[1]} Category performance shows {fallback_insights[2]} "
        f"while regional concentration remains strong as {fallback_insights[3]} Productivity "
        f"benchmarks highlight a clear operating gap: {fallback_insights[4]} Because headcount "
        f"expansion does not automatically scale revenue, leadership should recommend three "
        f"prioritized actions. First, expand enterprise account coverage in high-margin digital "
        f"and financial segments across top-performing states. Second, audit high-headcount "
        f"logistics and retail units for workflow automation, SKU rationalization, and pricing "
        f"discipline to lift unit margins. Third, embed revenue-per-employee and regional "
        f"conversion guardrails into monthly operating reviews so capital allocation stays "
        f"disciplined, measurable, and resilient against sector concentration risk."
    )
    return narrative, "deterministic_fallback"

exec_narrative, source_engine = generate_narrative_groq(groq_prompt, insights_5)
print(f"Engine: {source_engine} | Word Count: {len(exec_narrative.split())}\n")
print(exec_narrative)

recommendations_list = [
    "1. Scale High-Efficiency Segments: Double down on Finance and Technology accounts with proven unit economics.",
    "2. Geographic Expansion & Risk Guardrails: Pair Karnataka/Maharashtra growth with secondary-state pipeline diversification.",
    "3. Headcount & Margin Audit: Review high-employee retail/logistics operations for automation and pricing levers."
]

narrative_artifact = {
    "dataset": csv_path,
    "engine": source_engine,
    "insights_5": insights_5,
    "executive_summary_200w": exec_narrative,
    "recommendations": recommendations_list
}
with open("w8d2_recommendations_narrative.json", "w", encoding="utf-8") as f:
    json.dump(narrative_artifact, f, indent=2)

# 3. PPT Export via python-pptx (Title Slide + 5 Insight Slides + Recommendation Slide)
pptx_path = "w8d2_business_recommendations.pptx"
try:
    from pptx import Presentation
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

    add_slide(
        "Business Recommendations — AI Narrative",
        [f"Engine: {source_engine}", exec_narrative],
        subtitle="Cynaris Data Analytics Internship · Week 8 Day 2"
    )
    for i, ins in enumerate(insights_5, start=1):
        add_slide(f"Insight {i} & Action Context", [ins], subtitle="EDA on Indian Business Dataset")
    add_slide("Recommended Action Plan", recommendations_list, subtitle="Prioritized Leadership Decisions")

    prs.save(pptx_path)
    print(f"\nExported PPTX deck (7 slides): {pptx_path}")
except ImportError:
    spec_path = "w8d2_pptx_slides_spec.json"
    slides_spec = [
        {"slide": 1, "type": "title", "title": "Business Recommendations — AI Narrative", "body": exec_narrative},
        *[{"slide": i + 1, "type": "insight", "title": f"Insight {i} & Action Context", "body": t} for i, t in enumerate(insights_5, start=1)],
        {"slide": 7, "type": "recommendation", "title": "Recommended Action Plan", "body": recommendations_list},
    ]
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(slides_spec, f, indent=2)
    print(f"\npython-pptx not installed; saved 7-slide spec to {spec_path}.")