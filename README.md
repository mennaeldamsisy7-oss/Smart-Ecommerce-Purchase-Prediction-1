# Smart E-Commerce Purchase Prediction (Python Only)

A classification project using the UCI Online Shoppers Purchasing Intention Dataset. All project stages run with ordinary Python commands in VS Code. No Streamlit, browser dashboard, or web framework is required.

## Goal
Predict whether an online shopping session ends in a purchase (`Revenue`).

## Dataset
UCI Online Shoppers Purchasing Intention Dataset: 12,330 sessions, 17 input features and target `Revenue`. The CSV downloads automatically on first run (internet required for the first download).
Official page: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

## Algorithms
1. Naive Bayes (GaussianNB)
2. K-Nearest Neighbors (KNN)
3. Logistic Regression
4. Decision Tree
5. Random Forest

## Run in VS Code (Windows)
1. Extract the ZIP file.
2. In VS Code choose **File > Open Folder** and select `Smart_Ecommerce_Purchase_Prediction`.
3. Open **Terminal > New Terminal**.
4. Create an environment: `python -m venv .venv`
5. Activate it in PowerShell: `.venv\Scripts\Activate.ps1` (in CMD: `.venv\Scripts\activate.bat`).
6. Install libraries: `python -m pip install -r requirements.txt`
7. Run the full workflow: `python run_project.py`
8. Run the Python dashboard: `python app.py`

`python run_project.py` performs data cleaning, EDA, five-model training, cross-validation, hyperparameter tuning, and evaluation. `python app.py` prints dataset/model summaries and creates/displays a Matplotlib dashboard. Both are ordinary Python scripts.

## Evaluation notebook
Open `evaluation.ipynb` in VS Code with the Jupyter extension and run all cells after `python run_project.py` has completed.

## Generated outputs
- `data/raw/online_shoppers_intention.csv`: downloaded original dataset.
- `data/processed/cleaned_data.csv`: cleaned dataset.
- `results/model_comparison.csv`: model comparison metrics.
- `results/best_model.joblib`: selected trained model.
- `results/best_model_name.txt`: selected model and cross-validation score.
- `results/figures/`: EDA charts, confusion matrices, and `python_dashboard.png`.

## Methodology
- Remove exact duplicate rows.
- Impute missing numeric values with the median and categorical values with the mode.
- Remove rows with missing/unrecognized target values.
- Use stratified 80/20 train/test split.
- Use preprocessing pipelines to avoid data leakage during cross-validation.
- Use 5-fold StratifiedKFold and GridSearchCV with F1 scoring because the purchase class is the minority class.
- Select the best model by cross-validation F1, then report held-out test metrics.

No performance numbers are pre-filled or fabricated; the results are generated when you run the code.

## Dataset citation
Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q. License: CC BY 4.0.
