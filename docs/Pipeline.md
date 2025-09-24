    # Pipeline Architecture

1. Data Collection
   - Source: Google Drive link provided in the project brief.
2. Preprocessing
   - Imputation, scaling, timestamp parsing.
3. Feature Engineering
   - Moving averages, volatility, liquidity ratios, lag features.
4. Modeling
   - LightGBM / RandomForest, hyperparameter tuning option.
5. Evaluation
   - RMSE, MAE, R2 saved in JSON.
6. Deployment
   - Streamlit app for local inference; can be wrapped in a Flask API if needed.
