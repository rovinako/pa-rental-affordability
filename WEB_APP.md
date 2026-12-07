# The Rent Divide — web application

Use Python 3.13 (the original training manifest records 3.13.7).
From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard reads the latest polarization report and its linked training run. All report pages work with the committed CSV and PNG files. Predictions require the trusted original model files in `reports/training_20261207T002428_650958Z/`:

- `all_usable_selected_model.joblib`
- `at_least_100_renters_selected_model.joblib`

Request these from your partner. The app verifies their SHA-256 hashes against the analysis manifest before loading. If retraining instead, follow the original README through analysis to generate a matching new report and models. Never load untrusted joblib files. Do not commit API keys. Models are ignored by the existing Git configuration; arrange trusted model provisioning separately for deployment.

New files: app.py, .streamlit/config.toml, WEB_APP.md. requirements.txt adds Streamlit. Original ML code and reports are unchanged.
