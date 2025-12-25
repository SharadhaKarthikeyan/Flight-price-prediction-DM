# src/data_prep.py
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/US Airline Flight Routes and Fares 1993-2024.csv")
OUT_PATH = Path("data/processed/routes_fares_clean.csv")

REQUIRED = [
    "Year","quarter","fare","nsmiles","passengers","large_ms","carrier_lg"
]

def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw file not found: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH, low_memory=False)

    # ---- required columns present?
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}\nFound: {list(df.columns)}")

    # ---- types
    df["Year"]    = pd.to_numeric(df["Year"], errors="coerce").astype("Int64").astype("int64")
    df["quarter"] = pd.to_numeric(df["quarter"], errors="coerce").astype("Int64").astype("int64")
    for c in ["fare","nsmiles","passengers","large_ms"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["carrier_lg"] = df["carrier_lg"].astype("string")

    # ---- basic quality filters
    df = df[(df["fare"] > 0) & (df["nsmiles"] > 0)].copy()

    # ---- outlier handling (light winsorization 1%–99%) on skewed numerics
    for col in ["nsmiles", "passengers"]:
        lo, hi = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(lo, hi)

    # ---- time index for chronological splitting
    df["year_q"] = df["Year"]*10 + df["quarter"]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned dataset in {OUT_PATH}")
    print(f"Rows: {len(df):,} and Columns: {len(df.columns)}")

if __name__ == "__main__":
    main()
