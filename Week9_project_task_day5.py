import os
import json
import hashlib
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

CSV_PATH = "cleaned_indian_business_dataset.csv"
PIPELINE_DIR = "w9d5_pipeline_artifacts"
MANIFEST_PATH = os.path.join(PIPELINE_DIR, "w9d5_pipeline_manifest.json")

from Week9_project_task_day1 import run_da_experiment
from Week9_project_task_day2 import register_analyst_models
from Week9_project_task_day3 import track_ab_test
from Week9_project_task_day4 import compare_model_versions

def run_tracked_da_pipeline() -> dict:
    os.makedirs(PIPELINE_DIR, exist_ok=True)

    # 1. Data & EDA tracking (W9D1)
    eda_base = run_da_experiment(outlier_clip_quantile=1.00, min_employees=1)
    eda_clipped = run_da_experiment(outlier_clip_quantile=0.90, min_employees=1)

    # 2. Candidate registration & champion promotion (W9D2)
    registry_result = register_analyst_models()

    # 3. A/B test tracking (W9D3)
    ab_result = track_ab_test()

    # 4. Dashboard / version comparison (W9D4)
    comparison_result = compare_model_versions()

    checksum = None
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, "rb") as fh:
            checksum = hashlib.sha256(fh.read()).hexdigest()[:12]

    pipeline_run_id = hashlib.sha256(
        json.dumps(
            {
                "dataset_sha256_12": checksum,
                "eda_runs": [eda_base["run_id"], eda_clipped["run_id"]],
                "champion": registry_result.get("champion_candidate"),
                "ab_winner": ab_result.get("winner"),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:12]

    manifest = {
        "project": "EDA on Indian Business Dataset",
        "milestone": "W9D5 — Tracked DA Experiment Pipeline",
        "pipeline_run_id": pipeline_run_id,
        "dataset_file": CSV_PATH,
        "dataset_sha256_12": checksum,
        "stages": {
            "w9d1_eda_tracking": {
                "baseline_run_id": eda_base["run_id"],
                "clipped_run_id": eda_clipped["run_id"],
                "backend": eda_clipped["backend"],
            },
            "w9d2_model_registry": {
                "registered_model": registry_result.get("registered_model"),
                "champion_candidate": registry_result.get("champion_candidate"),
                "promotion": registry_result.get("promotion"),
            },
            "w9d3_ab_tracking": {
                "winner": ab_result.get("winner"),
                "run_ids": ab_result.get("run_ids"),
            },
            "w9d4_comparison": {
                "versions_compared": comparison_result.get("versions_compared"),
                "recommended_champion": comparison_result.get("recommended_champion"),
            },
        },
    }

    try:
        import mlflow

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("cynaris_w9d5_tracked_da_pipeline")
        with mlflow.start_run(run_name=f"pipeline_{pipeline_run_id}"):
            mlflow.log_params({
                "dataset_file": CSV_PATH,
                "dataset_sha256_12": checksum or "unknown",
                "champion_candidate": str(registry_result.get("champion_candidate")),
                "ab_winner": str(ab_result.get("winner")),
            })
            mlflow.log_metrics({
                "versions_compared": float(comparison_result.get("versions_compared", 0)),
                "clipped_row_count": float(eda_clipped["metrics"]["row_count"]),
            })
            mlflow.log_artifact(MANIFEST_PATH, artifact_path="pipeline")
    except Exception:
        pass

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("W9D5 TRACKED DA EXPERIMENT PIPELINE COMPLETE")
    print(json.dumps(manifest, indent=2))
    return manifest

if __name__ == "__main__":
    run_tracked_da_pipeline()