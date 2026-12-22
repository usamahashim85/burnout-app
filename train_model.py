"""
Rebuild the final burnout model used by the Streamlit app.

Reproduces the notebook's final step: Ridge (alpha = 50) with the same
preprocessing, fitted on the training + validation split (8,500 employees)
and evaluated once on the 1,500-employee test split.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "burnout_score"
LEVEL_ORDER = ["Junior", "Mid", "Senior", "Lead", "Director"]
BINARY_COLS = ["recent_promotion", "company_layoffs_recently"]

# Load data and drop the identifier and the outcome column (leakage)
df = pd.read_csv("employee_burnout_attrition.csv").drop(columns=["employee_id", "attrition_12m"])

# Same 70 / 15 / 15 split as the notebook
train_df, temp_df = train_test_split(df, test_size=0.30, random_state=RANDOM_STATE)
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=RANDOM_STATE)

numeric_cols = [c for c in df.columns if c not in BINARY_COLS + ["level", "department", TARGET]]

pipeline = Pipeline([
    ("preprocess", ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("ord", OrdinalEncoder(categories=[LEVEL_ORDER]), ["level"]),
            ("nom", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), ["department"]),
            ("bin", "passthrough", BINARY_COLS),
        ],
        verbose_feature_names_out=False,
    )),
    ("model", Ridge(alpha=50)),
])

trainval = pd.concat([train_df, val_df])
pipeline.fit(trainval.drop(columns=TARGET), trainval[TARGET])

# One-time test evaluation
pred = pipeline.predict(test_df.drop(columns=TARGET))
y = test_df[TARGET]
print(f"Test MAE  {mean_absolute_error(y, pred):.2f}")
print(f"Test RMSE {np.sqrt(mean_squared_error(y, pred)):.2f}")
print(f"Test R2   {r2_score(y, pred):.3f}")

joblib.dump(pipeline, "burnout_model.joblib")
print("Saved burnout_model.joblib")
