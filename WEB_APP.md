# The Rent Divide — web application

**Public app:** https://pa-rental-affordability.streamlit.app/

Use Python 3.13 (the original training manifest records 3.13.7).
From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard reads the latest polarization report and its linked training run. The repository includes the CSV reports, PNG charts, and both trained model files in `reports/training_20261207T002428_650958Z/`:

- `all_usable_selected_model.joblib`
- `at_least_100_renters_selected_model.joblib`

After cloning or pulling the repository, no separate model download or Census API key is needed to run the app. The app verifies the model files' SHA-256 hashes against the analysis manifest before loading. If retraining instead, follow the original README through analysis to generate a matching new report and models. Never load untrusted joblib files. Do not commit API keys. These two original models are tracked in Git; newly generated model files remain ignored by the existing Git configuration.

The entrypoint is `app.py`, the theme settings are in `.streamlit/config.toml`, and `requirements.txt` includes Streamlit and the model dependencies.

## Hosting on Streamlit Community Cloud

Deploy the public GitHub repository `rovinako/pa-rental-affordability`, branch `main`, with `app.py` as the entrypoint. In Advanced settings, select Python 3.13 to match the training environment. Dependencies, reports, charts, and the two original models are included in the repository. No secrets or Census API key are required for inference.

The app is deployed on Streamlit Community Cloud with Python 3.13. The public URL is listed above and in the README. Both study populations were checked on the hosted Community Predictor: the default profile returned 52.46% for all usable tracts and 50.71% for tracts with at least 100 eligible renters. The shared report includes the live link and a screenshot of the Model Performance page. Tedi is preparing the demonstration video.
