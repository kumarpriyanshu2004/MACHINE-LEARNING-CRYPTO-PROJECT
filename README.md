# Cryptocurrency Liquidity Prediction for Market Stability

This repository is a complete, ready-to-run **end-to-end** machine learning project skeleton for predicting cryptocurrency liquidity and detecting liquidity crises early.

**What you'll find here**
- `scripts/` : data download, preprocessing, feature engineering, training, evaluation scripts.
- `app/` : a Streamlit app for local inference and testing.
- `docs/` : HLD, LLD, pipeline architecture, EDA report, and final report templates.
- `utils/` : helper functions (model save/load, metrics).
- `data/` : place your dataset here. If no dataset is present, scripts will generate synthetic data to demonstrate the pipeline.

**Dataset**
The original dataset referenced in the project brief is on Google Drive. To use it, download the CSV(s) into `data/` (see `scripts/download_data.py` for an automated way using `gdown` if needed) or provide a path via CLI args.

**Quickstart**
1. Create a Python environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate      # or `venv\Scripts\activate` on Windows
   pip install -r requirements.txt
   ```
2. Run a quick demo (uses synthetic data if real data is missing):
   ```bash
   python scripts/train.py --data_path data/crypto.csv --output_dir output
   ```
3. Start the local app:
   ```bash
   streamlit run app/streamlit_app.py
   ```

All scripts are documented and include fallback options so you can run the full pipeline end-to-end without external downloads.
