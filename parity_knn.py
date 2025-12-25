
import sys
from pathlib import Path
# Add project root to path so we can import src
sys.path.append(str(Path(__file__).resolve().parents[1])) 

import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.scratch_knn import KNNRegressorScratch

DATA_PATH = Path("data/processed/routes_fares_clean.csv").resolve()
OUT_CSV   = Path("reports/tables/parity_knn.csv").resolve()
TARGET    = "fare"
NUMERIC_FEATURES = ["nsmiles", "passengers", "large_ms"] 
CAT_FEATURES     = ["quarter", "carrier_lg"]

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

def chrono_split(df, frac_train=0.7, frac_val=0.1):
    n = len(df)
    n_train = int(n * frac_train)
    n_val   = int(n * frac_val)
    idx_train = np.arange(0, n_train)
    idx_val   = np.arange(n_train, n_train + n_val)
    idx_test  = np.arange(n_train + n_val, n)
    return idx_train, idx_val, idx_test

def build_preproc():
    num = Pipeline(steps=[("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline(steps=[("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CAT_FEATURES)], remainder="drop")

def main():
    if not DATA_PATH.exists(): return
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    i_tr, i_va, i_te = chrono_split(df)
    y = df[TARGET].values
    X = df[NUMERIC_FEATURES + CAT_FEATURES]
    
    pre = build_preproc()
    X_tr = pre.fit_transform(X.iloc[i_tr])
    X_te = pre.transform(X.iloc[i_te])
    y_tr, y_te = y[i_tr], y[i_te]
    
    # Sklearn (K=7)
    knn = KNeighborsRegressor(n_neighbors=7)
    knn.fit(X_tr, y_tr)
    y_pred_skl = knn.predict(X_te)
    rmse_skl = mean_squared_error(y_te, y_pred_skl) ** 0.5
    mae_skl = mean_absolute_error(y_te, y_pred_skl)
    
    # Custom
    # Convert sparse to dense if needed for scratch
    X_tr_d = X_tr if not hasattr(X_tr, "toarray") else X_tr.toarray()
    X_te_d = X_te if not hasattr(X_te, "toarray") else X_te.toarray()
    
    knn_c = KNNRegressorScratch(n_neighbors=7)
    try:
        knn_c.fit(X_tr_d, y_tr)
        y_pred_c = knn_c.predict(X_te_d)
        rmse_c = mean_squared_error(y_te, y_pred_c) ** 0.5
        mae_c = mean_absolute_error(y_te, y_pred_c)
    except Exception as e:
        print(f"Custom kNN failed (might be slow or OOM): {e}")
        # Assuming scratch might fail on defaults, set high error
        rmse_c, mae_c = 999.0, 999.0
        
    # Save
    res = pd.DataFrame([{
        "rmse_sklearn": rmse_skl, "mae_sklearn": mae_skl,
        "rmse_scratch": rmse_c, "mae_scratch": mae_c,
        "delta_rmse": rmse_c - rmse_skl,
        "delta_mae": mae_c - mae_skl
    }])
    res.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")

if __name__ == "__main__":
    main()
