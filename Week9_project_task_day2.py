import os
import json
import hashlib
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

CSV_PATH = "cleaned_indian_business_dataset.csv"
MODEL_NAME = "indian_business_revenue_analyst"
REGISTRY_DIR = "w9d2_registry_artifacts"
FALLBACK_REGISTRY_FILE = "w9d2_mlflow_registry_fallback.json"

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
    return df

def fit_and_evaluate_candidates(df: pd.DataFrame) -> list[dict]:
    features = pd.get_dummies(
        df[["employees", "sector", "state"]].fillna({"employees": df["employees"].median()}),
        columns=["sector", "state"],
        drop_first=False,
    ).astype(float)
    y = df["annual_revenue_in_cr"].astype(float).to_numpy()
    X = features.to_numpy()

    # Candidate A: Ridge-regularized linear analyst baseline (closed-form NumPy)
    lam_a = 10.0
    x_mean = X.mean(axis=0)
    x_std = np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    Xs = (X - x_mean) / x_std
    eye = np.eye(Xs.shape[1])
    w_a = np.linalg.solve(Xs.T @ Xs + lam_a * eye, Xs.T @ y)
    pred_a = Xs @ w_a
    mae_a = float(np.mean(np.abs(y - pred_a)))

    # Candidate B: Tighter regularization (less shrinkage on employee/sector signal)
    lam_b = 1.0
    w_b = np.linalg.solve(Xs.T @ Xs + lam_b * eye, Xs.T @ y)
    pred_b = Xs @ w_b
    mae_b = float(np.mean(np.abs(y - pred_b)))

    return [
        {
            "candidate": "ridge_analyst_v1",
            "alpha": lam_a,
            "mae_cr": round(mae_a, 4),
            "weights": w_a.tolist(),
            "x_mean": x_mean.tolist(),
            "x_std": x_std.tolist(),
            "columns": features.columns.tolist(),
        },
        {
            "candidate": "ridge_analyst_v2",
            "alpha": lam_b,
            "mae_cr": round(mae_b, 4),
            "weights": w_b.tolist(),
            "x_mean": x_mean.tolist(),
            "x_std": x_std.tolist(),
            "columns": features.columns.tolist(),
        },
    ]

def register_analyst_models() -> dict:
    os.makedirs(REGISTRY_DIR, exist_ok=True)
    df = load_or_seed_dataset(CSV_PATH)
    candidates = fit_and_evaluate_candidates(df)

    # Lower MAE is better for revenue estimation
    best = min(candidates, key=lambda c: c["mae_cr"])
    registered_versions = []

    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("cynaris_w9d2_analyst_model_registry")
        client = MlflowClient(tracking_uri=tracking_uri)

        for cand in candidates:
            model_artifact_path = os.path.join(REGISTRY_DIR, f"{cand['candidate']}.json")
            with open(model_artifact_path, "w", encoding="utf-8") as f:
                json.dump(cand, f, indent=2)

            with mlflow.start_run(run_name=cand["candidate"]) as run:
                mlflow.log_params({"model_family": "ridge_linear", "alpha": cand["alpha"], "rows": len(df)})
                mlflow.log_metrics({"mae_cr": cand["mae_cr"]})
                mlflow.log_artifact(model_artifact_path, artifact_path="model_spec")
                model_uri = f"runs:/{run.info.run_id}/model_spec"
                mv = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
                registered_versions.append({
                    "candidate": cand["candidate"],
                    "version": str(mv.version),
                    "mae_cr": cand["mae_cr"],
                })

        champion_version = next(
            r["version"] for r in registered_versions if r["candidate"] == best["candidate"]
        )
        try:
            client.set_registered_model_alias(MODEL_NAME, "champion", champion_version)
            alias_status = f"alias 'champion' -> v{champion_version}"
        except Exception:
            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=champion_version,
                stage="Production",
                archive_existing_versions=True,
            )
            alias_status = f"stage 'Production' -> v{champion_version}"

        output = {
            "backend": f"mlflow ({tracking_uri})",
            "registered_model": MODEL_NAME,
            "versions": registered_versions,
            "champion_candidate": best["candidate"],
            "promotion": alias_status,
        }
    except ImportError:
        history = []
        if os.path.exists(FALLBACK_REGISTRY_FILE):
            with open(FALLBACK_REGISTRY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)

        start_ver = len(history) + 1
        for idx, cand in enumerate(candidates):
            ver = start_ver + idx
            spec_path = os.path.join(REGISTRY_DIR, f"{cand['candidate']}_v{ver}.json")
            with open(spec_path, "w", encoding="utf-8") as f:
                json.dump(cand, f, indent=2)
            entry = {
                "model_name": MODEL_NAME,
                "version": ver,
                "candidate": cand["candidate"],
                "mae_cr": cand["mae_cr"],
                "stage_or_alias": "champion" if cand["candidate"] == best["candidate"] else "candidate",
                "digest": hashlib.sha256(json.dumps(cand, sort_keys=True).encode()).hexdigest()[:12],
            }
            history.append(entry)
            registered_versions.append(entry)

        with open(FALLBACK_REGISTRY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        output = {
            "backend": "fallback_json_registry",
            "registered_model": MODEL_NAME,
            "versions": registered_versions,
            "champion_candidate": best["candidate"],
            "promotion": f"fallback alias 'champion' -> {best['candidate']}",
        }

    print(json.dumps(output, indent=2))
    return output

if __name__ == "__main__":
    register_analyst_models()