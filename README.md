# Flight Price Prediction (Category-C)

This project implements a comprehensive machine learning pipeline to predict flight prices using the "Flight Prices" dataset. It meets the "Category-C" requirements by including custom "from-scratch" implementations of core algorithms (Linear Regression, k-NN, Decision Trees) alongside standard library comparisons, wrapped in an interactive Streamlit GUI.

## Folder Structure

The `final_source` folder contains the following code artifacts:

*   **`baseline_train.py`**: The main execution script. It loads data, preprocesses it, trains all models (both library and custom), runs cross-validation, and generates the results/metrics used by the app.
*   **`requirements.txt`**: List of all Python dependencies required to run the project.
*   **`app/`**: Contains the source code for the Streamlit web application.
    *   `app.py`: The entry point for the dashboard.
*   **`src/`**: Core library code and custom algorithm implementations.
    *   `scratch_linear.py`: Custom Linear Regression (Gradient Descent).
    *   `scratch_knn.py`: Custom k-Nearest Neighbors.
    *   `scratch_tree.py`: Custom Decision Tree Regressor.
    *   `data_prep.py`: Data cleaning and preprocessing pipelines.
    *   `training.py`: Model training and evaluation logic.
*   **`scripts/`**: Utility scripts for verification and architecture generation.
    *   `parity_*.py`: Scripts that verify the custom implementations match sklearn baselines.
    *   `gen_arch.py`: Script to generate the System Architecture Diagram.

## Setup & Installation

1.  **Unzip the archive**: Extract the `final_source.zip` content to a folder.
2.  **Create a Virtual Environment** (Recommended):
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # Mac/Linux
    source .venv/bin/activate
    ```
3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

### 1. Training & Analysis Pipeline
To generate the models, metrics, and cross-validation results, run the baseline training script. This must be run **first** if the artifacts (models/.json files) are not present.

```bash
python baseline_train.py
```
*Note: This process may take some time as it trains multiple models and performs 5-fold cross-validation.*

### 2. Interactive Web Application
To launch the GUI Dashboard for model comparison, statistical analysis, and price prediction:

```bash
streamlit run app/app.py
```
The app will open automatically in your default web browser (typically at `http://localhost:8501`).

## Features
- **Leaderboard**: Compares RMSE, MAE, and R2 across Random Forest, Gradient Boosting, and Custom implementations.
- **Statistical Significance**: Performs Friedman and Pairwise Wilcoxon tests (with Holm correction) to validate model performance differences.
- **Implementation Check**: Verifies that custom algorithms match their Scikit-Learn counterparts (within tolerance).
- **Prediction Console**: Allows users to input flight details and get real-time price predictions.
