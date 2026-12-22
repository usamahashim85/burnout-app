# Employee Burnout Risk Predictor

Streamlit app for the MS Business Analytics capstone project *Employee Burnout Score Prediction*.

**Model:** Ridge regression (alpha = 50) · **Test performance:** MAE 5.51 · RMSE 6.97 · R² 0.826

## Pages
| Page | Purpose |
|---|---|
| Workforce Dashboard | Company-wide risk mix, burnout by level and department, how high-risk employees differ |
| Predict Burnout | Score one employee, see risk band, top drivers and suggested HR actions |
| What-if Simulator | Adjust workload, overtime, support, PTO and sleep to see the expected change |
| Insights & About | Key drivers, model comparison, HR recommendations, limitations |

## Files
| File | Description |
|---|---|
| `app.py` | Streamlit application |
| `burnout_model.joblib` | Trained pipeline (preprocessing + Ridge model) |
| `employee_burnout_attrition.csv` | Synthetic dataset (10,000 employees) used by the dashboard |
| `train_model.py` | Rebuilds `burnout_model.joblib` with the notebook's final settings |
| `requirements.txt` | Python packages with pinned versions |
| `.streamlit/config.toml` | App colour theme |

## Run locally (optional)
```
pip install -r requirements.txt
streamlit run app.py
```

## Disclaimer
Built on synthetic data for academic purposes. Decision support only; not a medical or HR diagnosis.
