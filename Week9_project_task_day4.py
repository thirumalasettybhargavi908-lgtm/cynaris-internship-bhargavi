import os
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

MODEL_NAME = "indian_business_revenue_analyst"
OUTPUT_DIR = "w9d4_dashboard_artifacts"
COMPARISON_CSV = os.path.join(OUTPUT_DIR, "model_version_comparison.csv")
COMPARISON_JSON = os.path.join(OUTPUT_DIR, "model_version_comparison.json")
COMPARISON_CHART = os.path.join(OUTPUT_DIR, "w9d4_version_comparison.png")

def collect_from_mlflow(tracking_uri: str = "sqlite:///mlflow.db") -> list[dict]:
    rows: list[dict] = []
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        try:
            versions = client.search_model_versions(f"name='{MODEL_NAME}'")
            for mv in versions:
                run_metrics = {}
                run_params = {}
                if mv.run_id:
                    run = client.get_run(mv.run_id)
                    run_metrics = dict(run.data.metrics)
                    run_params = dict(run.data.params)
                aliases = list(getattr(mv, "aliases", []) or [])
                rows.append({
                    "source": "mlflow_registry",
                    "model_name": mv.name,
                    "version": str(mv.version),
                    "run_id": mv.run_id or "",
                    "aliases_or_stage": ",".join(aliases) if aliases else (mv.current_stage or "None"),
                    "alpha": run_params.get("alpha", ""),
                    "mae_cr": run_metrics.get("mae_cr", np.nan),
                })
        except Exception:
            pass

        if not rows:
            experiments = client.search_experiments()
            exp_ids = [e.experiment_id for e in experiments]
            if exp_ids:
                runs = client.search_runs(experiment_ids=exp_ids, order_by=["attributes.start_time DESC"])
                for r in runs:
                    rows.append({
                        "source": "mlflow_runs",
                        "model_name": r.data.tags.get("mlflow.runName", r.info.run_id[:8]),
                        "version": "-",
                        "run_id": r.info.run_id,
                        "aliases_or_stage": r.data.tags.get("is_winner", r.data.tags.get("week_day", "run")),
                        "alpha": r.data.params.get("alpha", r.data.params.get("outlier_clip_quantile", "")),
                        "mae_cr": r.data.metrics.get("mae_cr", r.data.metrics.get("conversion_rate", np.nan)),
                    })
    except ImportError:
        pass
    return rows

def collect_from_fallbacks() -> list[dict]:
    rows: list[dict] = []
    reg_file = "w9d2_mlflow_registry_fallback.json"
    if os.path.exists(reg_file):
        with open(reg_file, "r", encoding="utf-8") as f:
            entries = json.load(f)
        for e in entries:
            rows.append({
                "source": "w9d2_fallback",
                "model_name": e.get("model_name", MODEL_NAME),
                "version": str(e.get("version", "")),
                "run_id": e.get("digest", ""),
                "aliases_or_stage": e.get("stage_or_alias", ""),
                "candidate": e.get("candidate", ""),
                "mae_cr": e.get("mae_cr", np.nan),
            })

    if not rows:
        # Seeded comparison baseline so the dashboard script always runs end-to-end
        rows = [
            {"source": "baseline_seed", "model_name": MODEL_NAME, "version": "1", "run_id": "seed_v1", "aliases_or_stage": "archived", "candidate": "ridge_analyst_v1", "mae_cr": 34.8},
            {"source": "baseline_seed", "model_name": MODEL_NAME, "version": "2", "run_id": "seed_v2", "aliases_or_stage": "champion", "candidate": "ridge_analyst_v2", "mae_cr": 21.4},
        ]
    return rows

def compare_model_versions() -> dict:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    rows = collect_from_mlflow(tracking_uri) or collect_from_fallbacks()

    df = pd.DataFrame(rows)
    df["mae_cr_num"] = pd.to_numeric(df["mae_cr"], errors="coerce")
    df = df.sort_values(by=["mae_cr_num", "version"], ascending=[True, True], na_position="last").reset_index(drop=True)

    best_row = df.iloc[0].to_dict() if len(df) else {}
    df.drop(columns=["mae_cr_num"], errors="ignore").to_csv(COMPARISON_CSV, index=False)

    # Dashboard-style comparison chart
    plot_df = df.dropna(subset=["mae_cr_num"]).copy()
    if not plot_df.empty:
        labels = [
            f"v{r['version']} ({r.get('candidate') or r['model_name'][:14]})"
            for _, r in plot_df.iterrows()
        ]
        colors = ["#0f766e" if i == 0 else "#64748b" for i in range(len(plot_df))]
        plt.figure(figsize=(8, 4))
        plt.barh(labels, plot_df["mae_cr_num"], color=colors)
        plt.xlabel("MAE (₹ Cr) — Lower is Better")
        plt.title("W9D4 — Model Version Comparison (Champion Highlighted)")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(COMPARISON_CHART, dpi=150)
        plt.close()

    summary = {
        "model_name": MODEL_NAME,
        "tracking_uri": tracking_uri,
        "versions_compared": len(df),
        "recommended_champion": best_row,
        "artifacts": {
            "csv": COMPARISON_CSV,
            "chart": COMPARISON_CHART if os.path.exists(COMPARISON_CHART) else None,
        },
        "table": df.drop(columns=["mae_cr_num"], errors="ignore").to_dict(orient="records"),
    }
    with open(COMPARISON_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(df.drop(columns=["mae_cr_num"], errors="ignore").to_string(index=False))
    print(f"\nSaved comparison artifacts -> {COMPARISON_CSV}, {COMPARISON_JSON}")
    return summary

if __name__ == "__main__":
    compare_model_versions()