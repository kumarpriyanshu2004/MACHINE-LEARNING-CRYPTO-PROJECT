    # Low Level Design (LLD)


    **scripts/download_data.py**
- Accepts a Google Drive URL and downloads to `data/crypto.csv` using `gdown`.

**scripts/preprocess.py**
- Loads raw CSV, imputes numeric columns with median, scales numeric features using StandardScaler.

**scripts/feature_engineering.py**
- Creates moving averages, volatility, liquidity ratios and lag features. Saves to `data/features_crypto.csv`.

**scripts/train.py**
- Loads `data/features_crypto.csv`, trains LightGBM or RandomForest, saves model and `metrics.json`.

**app/streamlit_app.py**
- Loads saved model and uploaded features CSV to produce predictions.

All modules are documented and contain CLI options for paths.
