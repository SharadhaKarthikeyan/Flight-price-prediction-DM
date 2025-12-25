# Benchmarking 5 library models on a chronological train/val/test split.
# Saving a leaderboard (CSV) and figures (Pred-vs-True, Residuals, Error by Season/Distance, Feature Importance).

import time
from pathlib import Path
import json
import uuid
import platform
import hashlib
import sys
import sklearn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_score
from scipy.stats import friedmanchisquare, wilcoxon
import statsmodels.stats.multitest as smm
from sklearn.pipeline import Pipeline


from src.training import (
    TARGET, NUM_COLS, CAT_COLS,
    get_preproc_pipeline, get_models, chrono_split, train_and_evaluate
)


# Paths 
BASE = Path(__file__).resolve().parent
DATA   = BASE / "data/processed/routes_fares_clean.csv"
FIGS   = BASE / "reports/figures"
TABLES = BASE / "reports/tables"
PREDS  = BASE / "reports/preds"
MODELS = BASE / "reports/models"

def get_file_hash(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest()

def get_env_info():
    return {
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__
    }

def get_fitted_params(pipe, num_cols, cat_cols):
    """Extract fitted parameters from the pipeline."""
    params = {}
    try:
        if not pipe: return {}
        # Access transformers
        prep = pipe.named_steps.get("prep")
        if not prep: return {}
        
        num_pipe = prep.named_transformers_.get("num")
        cat_pipe = prep.named_transformers_.get("cat")
        
        if num_pipe:
            # Numeric Stats
            imputer_num = num_pipe.named_steps.get("imp")
            scaler = num_pipe.named_steps.get("sc")
            
            if imputer_num and hasattr(imputer_num, "statistics_"):
                params["numeric_imputation"] = {
                    "strategy": imputer_num.strategy,
                    "medians": dict(zip(num_cols, imputer_num.statistics_.tolist()))
                }
            if scaler and hasattr(scaler, "mean_"):
                params["standardization"] = {
                    "means": dict(zip(num_cols, scaler.mean_.tolist())),
                    "variances": dict(zip(num_cols, scaler.var_.tolist()))
                }
        
        if cat_pipe:
            # Categorical Stats
            imputer_cat = cat_pipe.named_steps.get("imp")
            ohe = cat_pipe.named_steps.get("oh")
            
            if imputer_cat and hasattr(imputer_cat, "statistics_"):
                params["categorical_imputation"] = {
                    "strategy": imputer_cat.strategy,
                    "modes": dict(zip(cat_cols, imputer_cat.statistics_.tolist()))
                }
            
            if ohe and hasattr(ohe, "categories_"):
                # ohe.categories_ is a list of arrays, one per column
                params["one_hot_encoding"] = {
                    col: cats.tolist() for col, cats in zip(cat_cols, ohe.categories_)
                }
    except Exception as e:
        params["error"] = str(e)
    
    return params
FIGS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
PREDS.mkdir(parents=True, exist_ok=True)


def run_cv_analysis(models, X, y, k=5):
    """
    Runs 5-fold CV on all models for RMSE and MAE.
     Computes Friedman test (global) and Wilcoxon (pairwise vs best).
     Returns a dictionary of results.
    """
    print(f"\n--- Running {k}-Fold Cross-Validation on Dev Set (Train+Val) ---")
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    
    # Store raw fold scores
    # metrics: 'neg_root_mean_squared_error', 'neg_mean_absolute_error'
    # Sklearn returns negative scores for these, so we flip them back to positive.
    
    cv_data = {
        "rmse": {},
        "mae": {}
    }
    
    # 1. Run CV
    pre = get_preproc_pipeline()
    
    for name, est in models.items():
        print(f"  CV for {name}...")
        # Wrap in pipeline to handle preprocessing within each fold
        model_pipe = Pipeline([
            ("prep", pre),
            ("model", est)
        ])
        
        # RMSE
        scores_rmse = -cross_val_score(model_pipe, X, y, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
        cv_data["rmse"][name] = scores_rmse.tolist()
        
        # MAE
        scores_mae = -cross_val_score(model_pipe, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        cv_data["mae"][name] = scores_mae.tolist()
        
    results = {"fold_scores": cv_data, "global": {}, "pairwise": {}}
    
    # 2. Statistical Tests per Metric
    for metric in ["rmse", "mae"]:
        scores_map = cv_data[metric]
        model_names = list(scores_map.keys())
        data_matrix = [scores_map[m] for m in model_names]
        
        # A. Friedman Test (Global)
        stat, p_global = friedmanchisquare(*data_matrix)
        results["global"][metric] = {"stat": stat, "p_value": p_global}
        
        # B. Pairwise (Best vs Others)
        # Find "Best" by mean CV score (lowest error)
        means = {m: np.mean(s) for m, s in scores_map.items()}
        best_model = min(means, key=means.get)
        
        pairwise_res = []
        p_values = []
        
        other_models = [m for m in model_names if m != best_model]
        
        for other in other_models:
            # Wilcoxon Signed-Rank
            # We compare the fold vectors directly
            d = np.array(scores_map[other]) - np.array(scores_map[best_model])
            # checks if 'other' - 'best' is symmetric around zero.
            # d > 0 means other has higher error (worse).
            
            # Catch strict equality (e.g. if models are identical)
            if np.all(d == 0):
                 w_stat, p_raw = 0.0, 1.0
            else:
                 w_stat, p_raw = wilcoxon(d, alternative='two-sided')
                 
            mean_diff = np.mean(d)
            
            pairwise_res.append({
                "model": other,
                "best_model": best_model,
                "mean_diff": mean_diff,
                "p_raw": p_raw
            })
            p_values.append(p_raw)
            
        # Holm Correction
        if p_values:
            # reject: boolean array, p_corrected: corrected p-values
            try:
                reject, p_corrected, _, _ = smm.multipletests(p_values, alpha=0.05, method='holm')
                
                for i, res in enumerate(pairwise_res):
                    res["p_holm"] = p_corrected[i]
                    res["significant"] = bool(reject[i])
            except Exception as e:
                 print(f"Stats error (multipletests): {e}")
                 # Fallback if smm fails (e.g. p_values empty)
                 for res in pairwise_res:
                     res["p_holm"] = res["p_raw"]
                     res["significant"] = res["p_raw"] < 0.05
        
        results["pairwise"][metric] = pairwise_res

    # Save to JSON
    out_path = TABLES / "cv_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Saved CV analysis -> {out_path}")
    return results




def main():
    # Load data
    if not DATA.exists():
        raise FileNotFoundError(f"Processed CSV not found at: {DATA}")
    df = pd.read_csv(DATA, low_memory=False)

    # keep only columns we need
    need = [TARGET, "year_q"] + NUM_COLS + CAT_COLS
    df = df[need].copy()

    # Chronological train/val/test: 70/10/20 by time
    train, val, test = chrono_split(df)

    # Models
    models = get_models()

    rows = []
    best_name = None
    best_rmse = float("inf")
    best_pred = None

    for name, est in models.items():

        # Train & Eval
        res = train_and_evaluate(name, est, train, val, test)
        rows.append(res)
        
        # Unpack metrics/pred for plotting/selection
        pred = res["Test_Pred"]
        t_rmse = res["Test_RMSE"]
        
        # Save Test Predictions for Significance Testing
        pd.DataFrame({
            "y_true": test[TARGET].values,
            "y_pred": pred
        }).to_csv(PREDS / f"{name}_test.csv", index=False)

        # Figures for each model
        y_test = test[TARGET]
        
        # 1) Predicted vs True
        plt.figure()
        plt.scatter(y_test, pred, s=4, alpha=0.4)
        plt.xlabel("True fare")
        plt.ylabel("Predicted fare")
        plt.title(f"Pred vs True — {name}")
        plt.tight_layout()
        plt.savefig(FIGS / f"pred_vs_true_{name}.png", dpi=220)
        plt.close()

        # 2) Residuals vs Predicted
        resid = y_test - pred
        plt.figure()
        plt.scatter(pred, resid, s=4, alpha=0.4)
        plt.axhline(0, linestyle="--")
        plt.xlabel("Predicted fare")
        plt.ylabel("Residual (true - pred)")
        plt.title(f"Residuals — {name}")
        plt.tight_layout()
        plt.savefig(FIGS / f"residuals_{name}.png", dpi=220)
        plt.close()

        if t_rmse < best_rmse:
            best_rmse = t_rmse
            best_name = name
            best_pred = pred

    # Error by Season (quarter) & Distance bins for best model
    err = (y_test.to_numpy() - np.asarray(best_pred))
    season_tbl = (
        pd.DataFrame({"quarter": test["quarter"].to_numpy(), "abs_err": np.abs(err)})
          .groupby("quarter")["abs_err"].mean()
          .reset_index()
    )
    season_tbl.to_csv(TABLES / "error_by_quarter.csv", index=False)

    plt.figure()
    plt.plot(season_tbl["quarter"], season_tbl["abs_err"], marker="o")
    plt.xlabel("Quarter")
    plt.ylabel("Mean Absolute Error")
    plt.title(f"Error by Season (best: {best_name})")
    plt.tight_layout()
    plt.savefig(FIGS / "error_by_quarter.png", dpi=220)
    plt.close()

    bins   = [0, 500, 1000, 1500, 2000, 10000]
    labels = ["≤500", "500–1000", "1000–1500", "1500–2000", ">2000"]
    dist_bin = pd.cut(test["nsmiles"], bins=bins, labels=labels, include_lowest=True)
    dist_tbl = (
        pd.DataFrame({"bin": dist_bin, "abs_err": np.abs(err)})
          .groupby("bin")["abs_err"].mean()
          .reset_index()
    )
    dist_tbl.to_csv(TABLES / "error_by_distance.csv", index=False)

    plt.figure()
    plt.bar(dist_tbl["bin"].astype(str), dist_tbl["abs_err"].values)
    plt.xlabel("Distance bin (miles)")
    plt.ylabel("Mean Absolute Error")
    plt.title(f"Error by Distance (best: {best_name})")
    plt.tight_layout()
    plt.savefig(FIGS / "error_by_distance.png", dpi=220)
    plt.close()

    # Feature Importance (if model supports it)
    try:
        # Refit best model on train+val for importance
        best_est = models[best_name]
        pre = get_preproc_pipeline() # Get fresh preproc
        pipe_best = Pipeline([("prep", pre), ("model", best_est)])
        
        # Concat train+val
        X_train, y_train = train[NUM_COLS+CAT_COLS], train[TARGET]
        X_val, y_val     = val[NUM_COLS+CAT_COLS],   val[TARGET]
        
        X_trval = pd.concat([X_train, X_val], axis=0)
        y_trval = pd.concat([y_train, y_val], axis=0)
        pipe_best.fit(X_trval, y_trval)
        model = pipe_best.named_steps["model"]

        if hasattr(model, "feature_importances_"):
            # names after OHE
            ohe_step = pipe_best.named_steps["prep"] \
                                  .named_transformers_["cat"] \
                                  .named_steps["onehot"]
            cat_names = ohe_step.get_feature_names_out(CAT_COLS)
            feat_names = np.r_[NUM_COLS, cat_names]
            imp = pd.DataFrame({
                "feature": feat_names,
                "importance": model.feature_importances_
            }).sort_values("importance", ascending=False)
            imp.to_csv(TABLES / "feature_importance.csv", index=False)

            top = imp.head(15)
            plt.figure(figsize=(8, 5))
            plt.barh(top["feature"][::-1], top["importance"][::-1])
            plt.xlabel("Importance")
            plt.title(f"Feature Importance — {best_name}")
            plt.tight_layout()
            plt.savefig(FIGS / "feature_importance.png", dpi=220)
            plt.close()
    except Exception as e:
        print(f"(Feature importance skipped: {e})")

    # ----- CV Analysis (New) -----
    # Combine Train + Val for CV (Dev set)
    X_train = train[NUM_COLS + CAT_COLS]
    y_train = train[TARGET]
    X_val   = val[NUM_COLS + CAT_COLS]
    y_val   = val[TARGET]
    
    X_dev = pd.concat([X_train, X_val], axis=0)
    y_dev = pd.concat([y_train, y_val], axis=0)
    
    # Run the CV
    run_cv_analysis(models, X_dev, y_dev, k=5)

    # ----- Leaderboard & selection protocol -----
    res_df = pd.DataFrame(rows)
    # Protocol: sort by Val_RMSE (primary), then Test_MAE, then prediction latency
    res_df = res_df.sort_values(["Val_RMSE", "Test_MAE", "Predict_ms_per_row"]).reset_index(drop=True)
    res_df.to_csv(TABLES / "metrics_leaderboard.csv", index=False)

    print("\n=== Leaderboard (sorted by Val_RMSE, then Test_MAE, latency) ===")
    print(res_df.to_string(index=False))
    print(f"\nSaved tables  → {TABLES}")
    print(f"Saved figures → {FIGS}")
    print(f"Saved preds   → {PREDS}")

    # Save Comprehensive Run Config
    
    # 1. Dataset Fingerprint
    data_hash = get_file_hash(DATA)

    # 2. Extract training carriers & Split Reproducibility
    train, val, test = chrono_split(pd.read_csv(DATA, low_memory=False))
    train_carriers = sorted(train["carrier_lg"].astype(str).unique().tolist())
    
    # Test Window Range
    test_start = f"{test['Year'].min()}_Q{test['quarter'].min()}"
    test_end = f"{test['Year'].max()}_Q{test['quarter'].max()}"

    # 3. Model Hyperparameters & Metrics
    model_meta = []
    
    for r in rows:
        name = r["Model"]
        # Extract hyperparameters from trained models in memory
        est_params = {}
        if name in models:
            est = models[name]
            try:
                est_params = est.get_params()
            except:
                est_params = "N/A"
        
        model_meta.append({
            "name": name,
            "metrics": {
                "val_rmse": r["Val_RMSE"],
                "test_mae": r["Test_MAE"],
                "r2_score": r.get("Test_R2", "N/A")
            },
            "latency": {
                "ms_per_row": r["Predict_ms_per_row"],
                "batch_size": "1 (sequential loop)"
            },
            "hyperparameters": est_params
        })

    # 4. Preprocessing details from the best pipe
    fitted_params = get_fitted_params(pipe_best, NUM_COLS, CAT_COLS) if 'pipe_best' in locals() else {}

    # 5. Feature Schema
    # Check dtypes from loaded df, here we reload to check types
    df_schema = pd.read_csv(DATA, nrows=5)
    schema_map = {
        col: str(df_schema[col].dtype) for col in NUM_COLS + CAT_COLS if col in df_schema.columns
    }

    config = {
        "run_meta": {
            "run_id": str(uuid.uuid4())[:8],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "purpose": "Category-C benchmark",
            "app_version": "v1.0.0"
        },
        "environment": get_env_info(),
        "dataset": {
            "fingerprint_sha256": data_hash,
            "path": "data/processed/routes_fares_clean.csv",
            "target": TARGET,
            "schema": {
                "numeric": NUM_COLS,
                "categorical": CAT_COLS,
                "dtypes": schema_map
            },
            "split_info": {
                "method": "Chronological (Earliest->Latest)",
                "sizes": {
                    "train": len(train),
                    "val": len(val),
                    "test": len(test)
                },
                "test_window": f"{test_start} to {test_end}"
            }
        },
        "preprocessing": {
            "recipe": "Median Imputer (Num) / Most Frequent (Cat) -> StandardScaler -> OneHotEncoder",
            "fitted_parameters": fitted_params
        },
        "models": model_meta,
        "training_carriers": train_carriers # Kept at root
    }
    
    config_path = BASE / "reports/run_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
        
    print(f"Saved MAXIMIZED config → {config_path}")

if __name__ == "__main__":
    main()
