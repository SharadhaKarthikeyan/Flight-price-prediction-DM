
# app/app.py
import sys
from pathlib import Path
import time
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import streamlit as st
from scipy.stats import ttest_rel, friedmanchisquare, wilcoxon
import statsmodels.stats.multitest as smm
import matplotlib.pyplot as plt

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.training import (
    TARGET, NUM_COLS, CAT_COLS, 
    get_models, chrono_split, train_and_evaluate
)

# Configuration 
st.set_page_config(page_title="Flight Price", layout="wide", initial_sidebar_state="expanded")

# Paths
DATA_DIR = BASE_DIR / "data/processed"
DATA_FILE = DATA_DIR / "routes_fares_clean.csv"
REPORTS_DIR = BASE_DIR / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"
PREDS_DIR = REPORTS_DIR / "preds"
MODELS_DIR = REPORTS_DIR / "models"
CONFIG_FILE = REPORTS_DIR / "run_config.json"

# Styling (Navy/Brown/Beige) 
st.markdown("""
    <style>
    /* Global Text */
    .stApp {
        color: #00192F;
    }
    /* Headers - Navy */
    h1, h2, h3, h4 {
        color: #00192F !important;
        font-family: 'Helvetica Neue', sans-serif;
    }
    /* Sidebar - Greenish/Spruce set in config, text fix */
    .css-1d391kg {
        background-color: #9AB5AE;
    }
    /* Buttons - Brown */
    .stButton>button {
        background-color: #A26D5D !important;
        color: white !important;
        border-radius: 8px;
        border: none;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #8B5A4B !important;
    }
    /* Success/Info boxes */
    .stAlert {
        background-color: #DBDAD5; 
        color: #00192F;
    }
    </style>
""", unsafe_allow_html=True)

# Helpers
@st.cache_data(show_spinner=False)
def load_data():
    if not DATA_FILE.exists(): return None
    return pd.read_csv(DATA_FILE, low_memory=False)

@st.cache_data(show_spinner=False)
def load_config():
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            pass # File might be empty/writing
    return {}

@st.cache_data(show_spinner=False)
def load_leaderboard():
    path = TABLES_DIR / "metrics_leaderboard.csv"
    if not path.exists(): return None
    return pd.read_csv(path)

@st.cache_data(show_spinner=False)
def load_preds(model_name):
    path = PREDS_DIR / f"{model_name}_test.csv"
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_resource(show_spinner=False)
def load_pipeline(model_name):
    # 1. Try loading artifact
    path = MODELS_DIR / f"{model_name}.pkl"
    if path.exists():
        try:
            return joblib.load(path)
        except Exception:
            pass # Fallback
            
    # 2. Fallback: Train in-memory

    df = load_data()
    if df is not None:
        models = get_models(include_scratch=False)
        if model_name in models:
            train, val, test = chrono_split(df)
            res = train_and_evaluate(model_name, models[model_name], train, val, test) 
            return res.get("Pipeline")
    return None

def perform_ttest(df1, df2):
    e1 = (df1["y_true"] - df1["y_pred"]).abs()
    e2 = (df2["y_true"] - df2["y_pred"]).abs()
    t_stat, p_val = ttest_rel(e1, e2)
    diff = e1.mean() - e2.mean()
    n = len(e1)
    se = np.std(e1 - e2, ddof=1) / np.sqrt(n)
    return p_val, diff, diff - 1.96*se, diff + 1.96*se, n

# State
config = load_config()
training_carriers = config.get("training_carriers", [])
# Fallback carriers if config missing
if not training_carriers:
    training_carriers = ["AA", "DL", "UA", "WN", "AS", "NK", "B6", "F9", "HA", "G4", "SY"]

# Sidebar
st.sidebar.title("✈️ Flight Price")
page = st.sidebar.radio("Navigate", ["Dataset", "Results", "Implementation Check", "Predict", "Export"])
st.sidebar.markdown("---")

if not DATA_FILE.exists():
    st.sidebar.error("Data missing")
else:
    st.sidebar.caption(f"✅ Data Loaded")

lb = load_leaderboard()
if lb is not None:
    best_model_name = lb.sort_values("Val_RMSE").iloc[0]["Model"]
    st.sidebar.caption(f"🏆 Top Model: **{best_model_name}**")

# Pages

if page == "Dataset":
    st.title("Dataset Overview")
    with st.spinner("Loading dataset..."):
        df = load_data()
    
    if df is not None:
        st.subheader("Preview")
        st.dataframe(df.head(100), width="stretch", height=400)
        
        with st.expander("ⓘ Preprocessing Details"):
            st.markdown("""
            **Preprocessing Pipeline**:
            1. **Imputation**: Median for numeric, 'most_frequent' for categorical.
            2. **Feature Engineering**: One-Hot Encoding for `quarter`, `carrier_lg`.
            3. **Scaling**: Standard Scaler for numeric features.
            4. **Split**: Chronological (70% Train, 10% Val, 20% Test).
            """)
        
        st.subheader("Numeric Summary")
        # 1. Select numeric but exclude ID columns
        num_df = df.select_dtypes(include=np.number)
        drop_cols = [c for c in num_df.columns if c.lower().startswith("citymarketid") or c.lower().startswith("airportid")]
        num_df = num_df.drop(columns=drop_cols, errors="ignore")

        # 2. Compute Stats with p5/p95
        stats = num_df.describe(percentiles=[0.05, 0.5, 0.95]).T
        stats["missing"] = len(df) - stats["count"]

        # 3. Format/Rename
        stats = stats[["count", "missing", "mean", "std", "min", "5%", "50%", "95%", "max"]]
        stats = stats.rename(columns={"5%": "p5", "50%": "median", "95%": "p95"})
        stats = stats.rename(index={"nsmiles": "Distance (miles)"})

        st.dataframe(stats.style.format("{:.2f}"), width="stretch")
        st.caption("Summary statistics are computed on the loaded dataset before splitting; preprocessing is fit on Train only.")
    else:
        st.error("Dataset file not found.")

elif page == "Results":
    st.title("Model Benchmarks")
    with st.spinner("Loading results..."):
        if lb is not None:
            view = lb.sort_values(["Val_RMSE", "Test_MAE", "Predict_ms_per_row"], ascending=[True, True, True])
            st.dataframe(view, width="stretch", hide_index=True)
            
            # Diagnostics
            model_names = view["Model"].tolist()
            sel_model = st.selectbox("Select Model for Diagnostics", model_names, index=0)
            
            c_p, c_r = st.columns(2)
            with c_p:
                img = FIGURES_DIR / f"pred_vs_true_{sel_model}.png"
                if img.exists(): st.image(str(img), caption="Pred vs True")
                else: st.warning("Plot missing")
            with c_r:
                img = FIGURES_DIR / f"residuals_{sel_model}.png"
                if img.exists(): st.image(str(img), caption="Residuals")
                else: st.warning("Plot missing")
                
            # Significance (Top 2 Test Set)
            if len(model_names) >= 2:
                st.markdown("---")
                st.subheader("Significance Test (Top 2 on Test Set)")
                # M1 is Rank 1 (Best), M2 is Rank 2
                m1, m2 = model_names[0], model_names[1]
                df1, df2 = load_preds(m1), load_preds(m2)
                
                if df1 is not None and df2 is not None:
                    # ttest_rel returns p, mean_diff, CI_lo, CI_hi, n
                    # Our perform_ttest wrapper computes diff = e1 - e2 (MAE_M1 - MAE_M2)
                    p, d, lo, hi, n = perform_ttest(df1, df2)
                    
                    c1, c2 = st.columns(2)
                    c1.metric("p-value (Paired t-test)", f"{p:.4g}")
                    
                    # Logic: d = MAE(M1) - MAE(M2).
                    # Since M1 is best, we expect M1 < M2, so d should be NEGATIVE.
                    lbl_delta = f"Δ MAE ({m1} - {m2})"
                    c2.metric(lbl_delta, f"{d:.4f}")
                    st.caption(f"95% CI: [{lo:.4f}, {hi:.4f}], N={n}")
                    
                    if p < 0.05:
                        if d < 0:
                            st.success(f"Significant: **{m1}** outperforms **{m2}** (Lower Error).")
                        else:
                            st.success(f"Significant: **{m2}** outperforms **{m1}** (Lower Error).")
                    else:
                        st.warning("No significant difference detected on Test Set.")

            # Significance Section (CV)
            st.markdown("---")
            st.subheader("Statistical Significance (Cross-Validation)")
            
            # Load CV Results
            cv_res_path = TABLES_DIR / "cv_results.json"
            if cv_res_path.exists():
                with open(cv_res_path, "r") as f:
                    cv_res = json.load(f)
                
                # Metric Toggle
                metric_cv = st.radio("Metric", ["MAE", "RMSE"], horizontal=True)
                m_key = "mae" if metric_cv == "MAE" else "rmse"
                
                # Get fold scores
                scores_dict = cv_res["fold_scores"][m_key]
                # Filter for models present in leaderboard to be safe
                active_models = [m for m in model_names if m in scores_dict]
                
                if len(active_models) < 2:
                    st.warning("Not enough models for comparison.")
                else:
                    # 1. Boxplot (Distribution)
                    st.markdown("#### Per-Fold Score Distribution")
                    fig, ax = plt.subplots(figsize=(8, 3))
                    # Data list
                    plot_data = [scores_dict[m] for m in active_models]
                    ax.boxplot(plot_data, labels=active_models)
                    ax.set_ylabel(metric_cv)
                    ax.grid(axis='y', linestyle='--', alpha=0.7)
                    st.pyplot(fig)
                    
                    c_glob, c_pair = st.columns([1, 2])
                    
                    # 2. Live Global Friedman
                    # Constructing matrix (n_folds x n_models)
                    # Assuming all have same folds
                    matrix = np.array([scores_dict[m] for m in active_models]).T
                    stat, p_glob = friedmanchisquare(*[scores_dict[m] for m in active_models])
                    
                    with c_glob:
                        st.markdown("#### Global Test (Friedman)")
                        st.metric("Chi-Square Stat", f"{stat:.2f}")
                        st.metric("p-value", f"{p_glob:.4g}")
                        if p_glob < 0.05:
                            st.success("Significant differences detected.")
                        else:
                            st.info("No significant difference.")
                            
                    # 3. Live Pairwise (Wilcoxon + Holm)
                    with c_pair:
                        st.markdown("#### Pairwise vs Best (Wilcoxon + Holm)")
                        
                        # Identify Best Model by MEAN of current metric
                        means = {m: np.mean(scores_dict[m]) for m in active_models}
                        best_cv_model = min(means, key=means.get)
                        
                        scores_best = scores_dict[best_cv_model]
                        others = [m for m in active_models if m != best_cv_model]
                        
                        pairwise_res = []
                        p_raw_list = []
                        
                        for other in others:
                            scores_other = scores_dict[other]
                            # Alternative='greater': Test if Other Error > Best Error
                            # i.e., Best is significantly smaller
                            w_stat, p_w = wilcoxon(scores_other, scores_best, alternative='greater', zero_method='wilcox')
                            
                            delta = means[other] - means[best_cv_model] # Positive if Other > Best
                            pairwise_res.append({
                                "Model": other,
                                "delta": delta,
                                "p_raw": p_w
                            })
                            p_raw_list.append(p_w)
                            
                        # Python list matching is guaranteed order
                        if pairwise_res:
                            # Holm correction
                            reject, p_adj_list, _, _ = smm.multipletests(p_raw_list, alpha=0.05, method='holm')
                            
                            # update records
                            for i, rec in enumerate(pairwise_res):
                                rec["p_adj"] = p_adj_list[i]
                                rec["Result"] = "Significant" if p_adj_list[i] < 0.05 else "ns"
                            
                            pdf = pd.DataFrame(pairwise_res)
                            
                            # Format for display
                            col_delta = f"Δ {metric_cv} (Model - Best)"
                            pdf = pdf.rename(columns={"delta": col_delta})
                            
                            cols = ["Model", col_delta, "p_adj", "Result"]
                            st.dataframe(
                                pdf[cols].style.format({
                                    col_delta: "{:+.4f}",
                                    "p_adj": "{:.4f}"
                                }),
                                hide_index=True,
                                width=700
                            )
                            st.caption(f"Reference Best Model ({metric_cv}): **{best_cv_model}**")
                            st.caption("Adjusted p values shown using Holm correction on five folds.")



            else:
                st.warning("CV Analysis Results not found. Run `baseline_train.py` to generate.")


elif page == "Implementation Check":
    st.title("Implementation Check")
    st.markdown("Verifying custom 'from-scratch' implementations against scikit-learn baselines.")
    
    with st.spinner("Loading parity tables..."):
        # Load parity tables
        dfs = []
        for m, f in [("Linear", "parity_linear.csv"), ("kNN", "parity_knn.csv"), ("DecisionTree", "parity_tree.csv")]:
            p = pd.read_csv(TABLES_DIR / f) if (TABLES_DIR / f).exists() else None
            if p is not None:
                r = p.iloc[0]
                # Calculate Status
                d_rmse, d_mae = abs(r["delta_rmse"]), abs(r["delta_mae"])
                status = "Matches" if d_rmse < 0.1 and d_mae < 0.1 else "Investigate" # Tolerance 0.1
                
                dfs.append({
                    "Model": f"{m} (Custom)",
                    "RMSE (Library)": r["rmse_sklearn"],
                    "MAE (Library)": r["mae_sklearn"],
                    "RMSE (Custom)": r["rmse_scratch"],
                    "MAE (Custom)": r["mae_scratch"],
                    "ΔRMSE": r["delta_rmse"],
                    "ΔMAE": r["delta_mae"],
                    "Status": status
                })
    
    if dfs:
        st.caption("Tolerance: |Δ| < 0.1 USD ⇒ Matches")

        st.subheader("Equivalence Confirmation")
        st.dataframe(
            pd.DataFrame(dfs).style.map(lambda v: "color:red" if "Investigate" in str(v) else "color:green", subset=["Status"]),
            column_config={
                "RMSE (Library)": st.column_config.NumberColumn("RMSE (Library) (USD)", format="%.2f", help="Lower is better"),
                "MAE (Library)": st.column_config.NumberColumn("MAE (Library) (USD)", format="%.2f", help="Lower is better"),
                "RMSE (Custom)": st.column_config.NumberColumn("RMSE (Custom) (USD)", format="%.2f", help="Lower is better"),
                "MAE (Custom)": st.column_config.NumberColumn("MAE (Custom) (USD)", format="%.2f", help="Lower is better"),
                "ΔRMSE": st.column_config.NumberColumn("ΔRMSE", format="%.3f"),
                "ΔMAE": st.column_config.NumberColumn("ΔMAE", format="%.3f"),
                "Status": st.column_config.TextColumn("Status"),
            },
            width="stretch",
            hide_index=True
        )
        
        c1, c2 = st.columns([1, 1])
        with c1:
            st.info("""
            **Notes**:
            - **Data Split**: Chronological 70/10/20
            - **Preprocessing**: Fit on Train, applied to Val/Test.
            """)
        with c2:
            st.caption("Hyperparameters (Custom vs Lib):")
            st.json({
                "Linear": "GD with alpha=0.0 vs OLS",
                "kNN": "K=7, metric=euclidean (both)",
                "Tree": "Max Depth=8 (both)" # Adjust based on actual config
            })
            
    else:
        st.warning("Parity checks not run. Please ensure backend scripts have generated artifacts.")

elif page == "Predict":
    st.title("Prediction Console")
    st.markdown("Interactive pricing model.")
    
    # Full page loader wrapper check
    with st.spinner("Initializing Prediction Console..."):
        if lb is not None:
            models = lb["Model"].tolist()
            
            c_mod, _ = st.columns([1,1])
            model_name = c_mod.selectbox("Select Model", models, index=0)
            show_all = st.checkbox("Show all models comparison")
            
            # Load model (fast fallback if needed)
            pipe = load_pipeline(model_name)
            
            if pipe:
                st.success(f"Ready: **{model_name}**")
            else:
                st.warning(f"⚠️Artifact missing for **{model_name}**.")
                
            # Form
            with st.form("pred_form"):
                c1, c2, c3, c4 = st.columns(4)
                # Radio for constant visibility of 1,2,3,4
                q = c1.radio("Quarter", [1, 2, 3, 4], horizontal=True)
                # Use training carriers for sanity
                carrier = c2.selectbox("Carrier", training_carriers)
                dist = c3.number_input("Distance (miles)", 50, 5000, 1000)
                passengers = c4.number_input("Passengers", 1, 1000, 150)
                
                submit = st.form_submit_button("Predict Fare 💸")
            
            if submit:
                # Prepare row: Must have exact cols: nsmiles, passengers, large_ms, quarter, carrier_lg
                row = pd.DataFrame([{
                    "nsmiles": dist, 
                    "passengers": passengers, 
                    "large_ms": 0.2, # Default mean
                    "quarter": q, 
                    "carrier_lg": carrier
                }])
                
                # 1. Main Prediction
                if pipe:
                    try:
                        with st.spinner("Predicting..."):
                            start = time.perf_counter()
                            val = pipe.predict(row)[0]
                            ms = (time.perf_counter() - start) * 1000
                        st.markdown(f"### Predicted Fare: **${val:.2f}**")
                        st.caption(f"Time: {ms:.2f} ms")
                    except Exception as e:
                        st.error(f"Error: {e}")
                
                # 2. Show All Comparison
                if show_all:
                    st.markdown("---")
                    st.subheader("Model Comparison")
                    with st.spinner("Running all models..."):
                        all_res = {}
                        for m in models:
                            # Load quietly
                            p = load_pipeline(m)
                            if p:
                                try:
                                    all_res[m] = f"${p.predict(row)[0]:.2f}"
                                except:
                                    all_res[m] = "Error"
                            else:
                                all_res[m] = "N/A"
                        st.dataframe([all_res], width="stretch")

        else:
            st.error("Leaderboard not loaded. Cannot select models.")

elif page == "Export":
    st.title("Export Artifacts")
    c1, c2 = st.columns(2)
    with c1:
        if (TABLES_DIR / "metrics_leaderboard.csv").exists():
            with open(TABLES_DIR / "metrics_leaderboard.csv", "rb") as f:
                st.download_button("⬇️ Metrics CSV", f, "metrics.csv")
    with c2:
        if CONFIG_FILE.exists():
            with open(CONFIG_FILE, "rb") as f:
                st.download_button("⬇️ Run Config JSON", f, "config.json")
