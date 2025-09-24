"""evaluate.py
Loads saved model and evaluates on test split. Prints metrics and saves a CSV with predictions.
"""
import os, json, argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from utils.model_utils import load_model, regression_metrics
def main(features_path, model_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(features_path)
    X = df.drop(columns=['liquidity','timestamp'], errors='ignore')
    y = df['liquidity']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = load_model(model_path)
    # handle LightGBM model wrapper or scikit-learn object
    if hasattr(model, 'predict'):
        y_pred = model.predict(X_test)
    else:
        # try lgb.Booster
        y_pred = model.predict(X_test)
    metrics = regression_metrics(y_test, y_pred)
    with open(os.path.join(out_dir, 'eval_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    pred_df = X_test.copy()
    pred_df['y_true'] = y_test.values
    pred_df['y_pred'] = y_pred
    pred_df.to_csv(os.path.join(out_dir, 'predictions.csv'), index=False)
    print('Evaluation metrics saved to', out_dir)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', default='data/features_crypto.csv')
    parser.add_argument('--model', default='output/rf_model.joblib')
    parser.add_argument('--out_dir', default='output/eval')
    args = parser.parse_args()
    main(args.features, args.model, args.out_dir)
