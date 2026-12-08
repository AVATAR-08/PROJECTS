# Flood Risk Predictor (Streamlit)

Predicts flood risk from rain, temperature, pressure and wind speed using Random Forest or Logistic Regression.
Models are trained automatically at startup from `flood_dataset.csv` (about a second), so there is no pickle file to keep in sync.

## Files
- `app.py` - the Streamlit app
- `flood_dataset.csv` - training data (must sit next to `app.py`)
- `requirements.txt` - dependencies
- `.streamlit/config.toml` - server/theme settings
- `Dockerfile` - optional container deployment

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to a GitHub repository (all files, including `flood_dataset.csv`).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repo and branch, and set **Main file path** to `app.py`.
4. Click **Deploy**. Dependencies install from `requirements.txt` automatically.

## Deploy with Docker
```
docker build -t flood-risk-app .
docker run -p 8501:8501 flood-risk-app
```
Open http://localhost:8501. The same image runs on Render, Railway, Fly.io, Google Cloud Run, Azure Container Apps or AWS App Runner.

## Notes
- Python 3.10 to 3.13 is recommended.
- `FLOOD_RISK` in this dataset is perfectly separated by a rain threshold (about 0.85 mm), so scores near 100% are expected. Use for learning and demonstration only.
