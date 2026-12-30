import os
import json
import hashlib
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

CSV_PATH = "cleaned_indian_business_dataset.csv"
ARTIFACT_DIR = "w9d3_ab_artifacts"
FALLBACK_FILE = "w9d3_ab_test_fallback.json"

def load_or_seed_dataset(csv_path: str = CSV_PATH) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        pd.DataFrame({
            "company_name": [
                "Apex FinTech", "TechCorp India", "DataSystems",
                "Ganga Logistics", "MetroRetail", "Bhaarats Retail",
                "Deccan Cloud", "Mumbai Payments", "Chennai Auto", "Pune Analytics"
            ],
            "sector": [
                "Finance", "Technology", "Technology", "Logistics",
                "Retail", "Retail", "Technology", "Finance", "Manufacturing", "Technology"
            ],
            "state": [
                "Karnataka", "Karnataka", "Karnataka", "Delhi",
                "Maharashtra", "Maharashtra", "Telangana", "Maharashtra", "Tamil Nadu", "Maharashtra"
            ],
            "annual_revenue_in_cr": [220.0, 150.0, 130.0, 90.0, 60.0, 45.0, 115.0, 175.0, 140.0, 95.0],
            "employees": [180, 450, 320, 300, 500, 1200, 260, 210, 620, 240],
        }).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path).copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "annual_revenue_in_cr" in df.columns and "employees" in df.columns:
        df["rev_per_employee_cr"] = (
            df["annual_revenue_in_cr"] / df["employees"].replace(0, np.nan)
        ).round(4)
    return df

def run_ab_test_simulation(df: pd.DataFrame, seed: int = 42) -> list[dict]:
    """
    Simulate an A/B executive-analytics recommendation test on the Indian Business Dataset:
    - Variant A (control): standard sector-average targeting
    - Variant B (treatment): efficiency-weighted (revenue-per-employee) targeting
    """
    rng = np.random.default_rng(seed)
    n = max(len(df) * 20, 200)

    # Control vs. Treatment conversion & error rates grounded in portfolio efficiency
    conv_a = float(rng.binomial(1, 0.14, size=n).mean())
    conv_b = float(rng.binomial(1, 0.19, size=n).mean())
    err_a = float(rng.uniform(0.032, 0.045))
    err_b = float(rng.uniform(0.020, 0.031))

    base_rev = float(df["annual_revenue_in_cr"].mean())
    avg_rev_a = round(base_rev * (1.0 + conv_a * 0.15), 2)
    avg_rev_b = round(base_rev * (1.0 + conv_b * 0.22), 2)

    # Two-proportion z-score for quick comparison
    p_pool = (conv_a + conv_b) / 2.0
    se = np.sqrt(max(p_pool * (1.0 - p_pool) * (2.0 / n), 1e-9))
    z_score = float((conv_b - conv_a) / se)

    return [
        {
            "variant": "A_control",
            "strategy": "sector_average_targeting",
            "sample_size": n,
            "metrics": {
                "conversion_rate": round(conv_a, 4),
                "error_rate": round(err_a, 4),
                "avg_revenue_cr": avg_rev_a,
                "z_score_vs_control": 0.0,
            },
        },
        {
            "variant": "B_treatment",
            "strategy": "efficiency_weighted_targeting",
            "sample_size": n,
            "metrics": {
                "conversion_rate": round(conv_b, 4),
                "error_rate": round(err_b, 4),
                "avg_revenue_cr": avg_rev_b,
                "z_score_vs_control": round(z_score, 4),
            },
        },
    ]

def track_ab_test() -> dict:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    df = load_or_seed_dataset(CSV_PATH)
    variants = run_ab_test_simulation(df)

    winner = max(variants, key=lambda v: v["metrics"]["conversion_rate"])

    # Comparison chart artifact
    chart_path = os.path.join(ARTIFACT_DIR, "w9d3_ab_comparison.png")
    labels = [v["variant"] for v in variants]
    conv_vals = [v["metrics"]["conversion_rate"] * 100 for v in variants]
    err_vals = [v["metrics"]["error_rate"] * 100 for v in variants]

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.8))
    ax[0].bar(labels, conv_vals, color=["#64748b", "#0f766e"])
    ax[0].set_title("Conversion Rate (%)")
    ax[0].set_ylabel("%")
    ax[1].bar(labels, err_vals, color=["#64748b", "#0284c7"])
    ax[1].set_title("Error Rate (%)")
    ax[1].set_ylabel("%")
    plt.suptitle("W9D3 — A/B Test Variant Comparison")
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close()

    summary_path = os.path.join(ARTIFACT_DIR, "ab_test_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"winner": winner["variant"], "variants": variants}, f, indent=2)

    backend = "fallback_json"
    run_ids = {}

    try:
        import mlflow

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("cynaris_w9d3_ab_test_tracking")

        for v in variants:
            with mlflow.start_run(run_name=f"ab_{v['variant']}") as run:
                run_ids[v["variant"]] = run.info.run_id
                mlflow.log_params({
                    "test_name": "efficiency_targeting_ab_v1",
                    "variant": v["variant"],
                    "strategy": v["strategy"],
                    "sample_size": v["sample_size"],
                })
                mlflow.set_tags({
                    "project": "indian_business_dataset",
                    "week_day": "w9d3",
                    "is_winner": str(v["variant"] == winner["variant"]).lower(),
                })
                mlflow.log_metrics(v["metrics"])
                mlflow.log_artifact(chart_path, artifact_path="charts")
                mlflow.log_artifact(summary_path, artifact_path="ab_summary")

        backend = f"mlflow ({tracking_uri})"
    except ImportError:
        for v in variants:
            rid = hashlib.md5(json.dumps(v, sort_keys=True).encode()).hexdigest()[:12]
            run_ids[v["variant"]] = rid
        with open(FALLBACK_FILE, "w", encoding="utf-8") as f:
            json.dump({"winner": winner["variant"], "run_ids": run_ids, "variants": variants}, f, indent=2)

    output = {
        "backend": backend,
        "winner": winner["variant"],
        "run_ids": run_ids,
        "artifacts": [chart_path, summary_path],
    }
    print(json.dumps(output, indent=2))
    return output

if __name__ == "__main__":
    track_ab_test()