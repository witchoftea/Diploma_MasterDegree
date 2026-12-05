import pickle
from pathlib import Path

import pandas as pd

# ----------------------------- CONFIG ---------------------------------------
DATA_DIR = Path("saved_models")  # folder with the pkl files
OUT_DIR = Path("outputs")        # folder for saved output
OUT_DIR.mkdir(exist_ok=True)

BASELINE = "Persistence"
MODELS = [BASELINE, "SARIMAX", "XGBoost"]
POLLUTANTS = ["NO2", "PM25"]


def find_pkl(model: str, pollutant: str) -> Path:
    """Find <model>_<pollutant>.pkl in DATA_DIR, ignoring upper/lower case."""
    target = f"{model}_{pollutant}.pkl".lower()
    files = list(DATA_DIR.glob("*.pkl"))
    for f in files:
        if f.name.lower() == target:
            return f
    raise FileNotFoundError(
        f"Could not find '{model}_{pollutant}.pkl' in '{DATA_DIR.resolve()}'. "
        f"Files found there: {[f.name for f in files]}"
    )


PKL_PATHS = {(m, p): find_pkl(m, p) for m in MODELS for p in POLLUTANTS}
# -----------------------------------------------------------------------------


def load_metrics(path: Path) -> dict:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["metrics"] if "metrics" in obj else obj


def main():
    # ---- 1. read metrics, save ----------------------------------------------
    rows = []
    for (model, pollutant), path in PKL_PATHS.items():
        m = load_metrics(path)
        rmse = float(m["RMSE"])
        rows.append({
            "model": model,
            "pollutant": pollutant,
            "MAE": float(m["MAE"]),
            "RMSE": rmse,
        })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False)
    metrics.to_pickle(OUT_DIR / "metrics.pkl")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- 2. skill score relative to persistence -----------------------------
    base = metrics[metrics["model"] == BASELINE].set_index("pollutant")

    skill_rows = []
    for _, r in metrics[metrics["model"] != BASELINE].iterrows():
        b = base.loc[r["pollutant"]]
        skill_rows.append({
            "model": r["model"],
            "pollutant": r["pollutant"],
            "skill_MAE": 1.0 - r["MAE"] / b["MAE"],
            "skill_RMSE": 1.0 - r["RMSE"] / b["RMSE"],
        })

    skill = pd.DataFrame(skill_rows)
    skill.to_csv(OUT_DIR / "skill_scores.csv", index=False)
    skill.to_pickle(OUT_DIR / "skill_scores.pkl")
    print("\nSkill scores vs persistence")
    print(skill.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()