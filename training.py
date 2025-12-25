
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import joblib
from pathlib import Path

from src.scratch_linear import LinearRegressorScratch
from src.scratch_knn import KNNRegressorScratch
from src.scratch_tree import DecisionTreeRegressorScratch

# ---------- Config ----------
TARGET   = "fare"
NUM_COLS = ["nsmiles", "passengers", "large_ms"]
CAT_COLS = ["quarter", "carrier_lg"]

# ---------- Helpers ----------
def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)

def get_preproc_pipeline():
    """
    Returns the ColumnTransformer for preprocessing.
    """
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
    ])

    # Version-proof OneHotEncoder
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", ohe),
    ])

    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])

def get_models(include_scratch=False):
    """
    Returns a dictionary of models to train.
    """
    models = {
        "Linear":           LinearRegression(),
        "kNN":              KNeighborsRegressor(n_neighbors=7),
        "DecisionTree":     DecisionTreeRegressor(max_depth=8, random_state=42),
        "RandomForest":     RandomForestRegressor(n_estimators=200, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }
    
    if include_scratch:
        models.update({
            "ScratchLinear": LinearRegressorScratch(alpha=0.0), # Example params
            "ScratchKNN": KNNRegressorScratch(n_neighbors=7),
            "ScratchTree": DecisionTreeRegressorScratch(max_depth=6) 
        })
        
    return models

def chrono_split(df, target_col=TARGET):
    """
    Chronological train/val/test: 70/10/20 by time
    """
    # Ensure sorted by time if not already? The user said "dataset is chronological" usually, 
    # but let's assume df is pre-loaded or we use the 'year_q' logic.
    # The existing baseline_train.py uses quantile values of 'year_q'.
    
    q70, q80 = np.quantile(df["year_q"], [0.70, 0.80])
    train = df[df["year_q"] <= q70].copy()
    val   = df[(df["year_q"] > q70) & (df["year_q"] <= q80)].copy()
    test  = df[df["year_q"] > q80].copy()
    
    return train, val, test

def train_and_evaluate(model_name, model_instance, train_df, val_df, test_df):
    """
    Trains a single model, evaluates on Val and Test, and returns metrics + predictions.
    """
    X_train, y_train = train_df[NUM_COLS + CAT_COLS], train_df[TARGET]
    X_val,   y_val   = val_df[NUM_COLS + CAT_COLS],   val_df[TARGET]
    X_test,  y_test  = test_df[NUM_COLS + CAT_COLS],  test_df[TARGET]
    
    pre = get_preproc_pipeline()
    pipe = Pipeline([("prep", pre), ("model", model_instance)])
    
    # Train
    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_ms = (time.time() - t0) * 1000.0
    
    # Val
    vpred = pipe.predict(X_val)
    # Fix for older sklearn if needed, or just use **0.5
    v_rmse = mean_squared_error(y_val, vpred) ** 0.5
    v_mae  = mean_absolute_error(y_val, vpred)
    v_r2   = r2_score(y_val, vpred)
    
    # Test
    t1 = time.time()
    pred = pipe.predict(X_test)
    pred_ms = (time.time() - t1) * 1000.0 / max(len(X_test), 1)
    
    t_rmse = mean_squared_error(y_test, pred) ** 0.5
    t_mae  = mean_absolute_error(y_test, pred)
    t_r2   = r2_score(y_test, pred)

    # Save artifact
    REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
    MODELS_DIR  = REPORTS_DIR / "models"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / f"{model_name}.pkl")
    
    return {
        "Model": model_name,
        "Val_RMSE": v_rmse, "Val_MAE": v_mae, "Val_R2": v_r2,
        "Test_RMSE": t_rmse, "Test_MAE": t_mae, "Test_R2": t_r2,
        "Fit_ms": fit_ms, "Predict_ms_per_row": pred_ms,
        "Test_Pred": pred,
        "Pipeline": pipe
    }
