"""train.py
Trains a model to predict liquidity. Uses LightGBM/XGBoost or a RandomForest fallback.
Produces a model file and evaluation metrics JSON.
"""
import argparse, os, json
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
try:
    import lightgbm as lgb
except:
    lgb = None
from utils.model_utils import save_model, regression_metrics

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)

def main(features_path, output_dir, test_size=0.2, random_state=42):
    os.makedirs(output_dir, exist_ok=True)
    try:
        df = load_data(features_path)
    except Exception as e:
        print("Could not find features file:", e)
        print("Please run scripts/preprocess.py and scripts/feature_engineering.py or provide", features_path)
        return
    target = 'liquidity'
    X = df.drop(columns=[target, 'timestamp'], errors='ignore')
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, shuffle=False)
    if lgb is not None:
        print("Training LightGBM model...")
        train_data = lgb.Dataset(X_train, label=y_train)
        params = {'objective':'regression', 'metric':'rmse', 'verbosity':-1}
        model = lgb.train(params, train_data, num_boost_round=100)
        # predict
        y_pred = model.predict(X_test)
        save_model(model, os.path.join(output_dir, 'lgb_model.txt'))
    else:
        print("Training RandomForest fallback...")
        model = RandomForestRegressor(n_estimators=100, random_state=random_state)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        save_model(model, os.path.join(output_dir, 'rf_model.joblib'))
    metrics = regression_metrics(y_test, y_pred)
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print('Training finished. Metrics:', metrics)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', default='data/features_crypto.csv')
    parser.add_argument('--output_dir', default='output', help='Directory to save model and metrics')
    args = parser.parse_args()
    main(args.features, args.output_dir)
