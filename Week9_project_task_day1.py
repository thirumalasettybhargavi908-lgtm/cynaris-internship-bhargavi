# Week 9, Day 1 — MLflow Tracking — Log DA Experiments
# Project: EDA on Indian Business Dataset

import os
import json
import hashlib
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

CSV_PATH = "cleaned_indian_business_dataset.csv"
ARTIFACT_DIR = "w9d1_mlflow_artifacts"
FALLBACK_TRACKING_FILE = "w9d1_mlflow_fallback_runs.json"


def load_or_seed_dataset(csv_path: str = CSV_PATH) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        pd.DataFrame({
            "company_name": [
                "Apex FinTech", "TechCorp India", "DataSystems",
                "Ganga Logistics", "MetroRetail", "Bhaarats Retail"
            ],
            "sector": ["Finance", "Technology", "Technology", "Logistics", "Retail", "Retail"],
            "state": ["Karnataka", "Karnataka", "Karnataka", "Delhi", "Maharashtra", "Maharashtra"],
            "annual_revenue_in_cr": [220.0, 150.0, 130.0, 90.0, 60.0, 45.0],
            "employees": [180, 450, 320, 300, 500, 1200],
        }).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path).copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "annual_revenue_in_cr" in df.columns and "employees" in df.columns:
        df["rev_per_employee_cr"] = (
            df["annual_revenue_in_cr"] / df["employees"].replace(0, np.nan)
        ).round(4)
    return df


def dataset_checksum(csv_path: str) -> str:
    with open(csv_path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


def run_da_experiment(outlier_clip_quantile: float = 0.99, min_employees: int = 1) -> dict:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    raw_df = load_or_seed_dataset(CSV_PATH)

    df = raw_df[raw_df["employees"] >= min_employees].copy()
    rev_cap = float(df["annual_revenue_in_cr"].quantile(outlier_clip_quantile))
    df["annual_revenue_clipped_cr"] = df["annual_revenue_in_cr"].clip(upper=rev_cap)
    df["rev_per_employee_cr"] = (
        df["annual_revenue_clipped_cr"] / df["employees"].replace(0, np.nan)
    ).round(4)

    sector_rev = df.groupby("sector")["annual_revenue_clipped_cr"].sum().sort_values(ascending=False)
    state_rev = df.groupby("state")["annual_revenue_clipped_cr"].sum().sort_values(ascending=False)

    metrics = {
        "row_count": float(len(df)),
        "total_revenue_cr": float(df["annual_revenue_clipped_cr"].sum()),
        "mean_revenue_cr": float(df["annual_revenue_clipped_cr"].mean()),
        "median_revenue_cr": float(df["annual_revenue_clipped_cr"].median()),
        "mean_rev_per_employee_cr": float(df["rev_per_employee_cr"].mean()),
        "null_cells_total": float(df.isna().sum().sum()),
        "top_sector_share_pct": float(sector_rev.iloc[0] / max(sector_rev.sum(), 1e-9) * 100.0),
    }

    params = {
        "dataset_file": CSV_PATH,
        "dataset_sha256_12": dataset_checksum(CSV_PATH),
        "outlier_clip_quantile": outlier_clip_quantile,
        "min_employees": min_employees,
        "revenue_cap_cr": round(rev_cap, 4),
    }

    tags = {
        "project": "indian_business_dataset",
        "internship": "cynaris_da_3m",
        "week_day": "w9d1",
        "top_sector": str(sector_rev.index[0]),
        "top_state": str(state_rev.index[0]),
    }

    # Artifacts
    summary_path = os.path.join(ARTIFACT_DIR, "eda_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "params": params,
                "tags": tags,
                "metrics": metrics,
                "sector_revenue_cr": sector_rev.round(2).to_dict(),
                "state_revenue_cr": state_rev.round(2).to_dict(),
            },
            f,
            indent=2,
        )

    chart_path = os.path.join(ARTIFACT_DIR, "w9d1_sector_revenue.png")
    plt.figure(figsize=(7, 4))
    sector_rev.plot(kind="bar", color="#0f766e")
    plt.title("W9D1 — Revenue by Sector (Clipped ₹ Cr)")
    plt.ylabel("Revenue (₹ Cr)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close()

    backend = "fallback_json"
    run_id = None

    try:
        import mlflow

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("cynaris_w9d1_indian_business_eda")

        with mlflow.start_run(run_name=f"eda_q{outlier_clip_quantile}") as run:
            run_id = run.info.run_id
            mlflow.log_params(params)
            mlflow.set_tags(tags)
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(summary_path, artifact_path="eda")
            mlflow.log_artifact(chart_path, artifact_path="charts")
        backend = f"mlflow ({tracking_uri})"
    except ImportError:
        run_id = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
        history = []
        if os.path.exists(FALLBACK_TRACKING_FILE):
            with open(FALLBACK_TRACKING_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        history.append({"run_id": run_id, "params": params, "tags": tags, "metrics": metrics})
        with open(FALLBACK_TRACKING_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    result = {
        "backend": backend,
        "run_id": run_id,
        "metrics": metrics,
        "artifacts": [summary_path, chart_path],
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    # Log two comparable DA experiment runs (baseline vs. tighter outlier clip)
    run_da_experiment(outlier_clip_quantile=1.00, min_employees=1)
    run_da_experiment(outlier_clip_quantile=0.90, min_employees=1)