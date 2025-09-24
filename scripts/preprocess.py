"""preprocess.py
Loads raw CSV, handles missing values, and normalizes numeric features.
Falls back to synthetic data if file is missing.
Produces a cleaned CSV at data/clean_crypto.csv
"""
import os, argparse
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def synthetic_data(path, n=2000, seed=42):
    # Generate synthetic time-series-like features for demo
    np.random.seed(seed)
    df = pd.DataFrame({
        'timestamp': pd.date_range(start='2016-01-01', periods=n, freq='H'),
        'price': np.cumsum(np.random.randn(n)) + 100,
        'volume': np.abs(np.random.randn(n) * 1000 + 2000),
        'tx_count': np.abs(np.random.poisson(5, size=n)),
        'social_score': np.clip(np.random.randn(n).cumsum() / 50 + 0.5, 0, None)
    })
    # liquidity proxy (target) - synthetic
    df['liquidity'] = (df['volume'] / (df['price'].rolling(24, min_periods=1).std().fillna(1))) 
    df['liquidity'] = (df['liquidity'] - df['liquidity'].min()) / (df['liquidity'].max() - df['liquidity'].min())
    df.to_csv(path, index=False)
    return df

def main(raw_path, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not os.path.exists(raw_path):
        print("Raw data not found at", raw_path)
        print("Generating synthetic dataset for demo...")
        df = synthetic_data(out_path)
        print("Synthetic data saved to", out_path)
        return
    df = pd.read_csv(raw_path, parse_dates=['timestamp'] if 'timestamp' in pd.read_csv(raw_path, nrows=1).columns else None)
    # Basic cleaning
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    imputer = SimpleImputer(strategy='median')
    df[num_cols] = imputer.fit_transform(df[num_cols])
    # scaling numeric features (except target if present)
    scaler = StandardScaler()
    if 'liquidity' in num_cols:
        num_cols.remove('liquidity')
    df[num_cols] = scaler.fit_transform(df[num_cols])
    df.to_csv(out_path, index=False)
    print("Preprocessed data saved to", out_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', default='data/crypto.csv', help='Raw CSV path')
    parser.add_argument('--out', default='data/clean_crypto.csv', help='Output cleaned CSV path')
    args = parser.parse_args()
    main(args.raw, args.out)
