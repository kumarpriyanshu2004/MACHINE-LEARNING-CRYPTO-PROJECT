    # High Level Design (HLD)


    **Goal:** Predict cryptocurrency liquidity to detect potential liquidity crises.


    **Components**:

- Data Ingestion: manual download or automated via `scripts/download_data.py`.
- Preprocessing: `scripts/preprocess.py` handles missing values and scaling.
- Feature Engineering: `scripts/feature_engineering.py` creates rolling windows, volatility, and lag features.
- Modeling: `scripts/train.py` trains LightGBM (preferred) or RandomForest fallback.
- Evaluation: `scripts/evaluate.py` generates metrics and prediction CSVs.
- Deployment: `app/streamlit_app.py` provides a simple UI.

**Data Flow**: Raw CSV -> cleaned CSV -> features CSV -> model training -> saved model -> app inference
