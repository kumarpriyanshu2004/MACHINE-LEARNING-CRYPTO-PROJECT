"""feature_engineering.py
Creates features useful for liquidity prediction: moving averages, volatility windows, liquidity ratios, lag features.
"""
import pandas as pd, numpy as np, argparse, os
def create_features(df):
    df = df.copy()
    df['price_ma_3'] = df['price'].rolling(3, min_periods=1).mean()
    df['price_ma_24'] = df['price'].rolling(24, min_periods=1).mean()
    df['volatility_24'] = df['price'].rolling(24, min_periods=1).std().fillna(0)
    df['volume_ma_24'] = df['volume'].rolling(24, min_periods=1).mean()
    # liquidity ratio example (volume / volatility)
    df['liq_ratio'] = df['volume_ma_24'] / (df['volatility_24'].replace(0, 1))
    # lag features
    for lag in [1,3,6,24]:
        df[f'liq_lag_{lag}'] = df['liquidity'].shift(lag).fillna(method='bfill')
    df = df.dropna().reset_index(drop=True)
    return df
def main(in_path, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df = pd.read_csv(in_path, parse_dates=['timestamp'] if 'timestamp' in pd.read_csv(in_path, nrows=1).columns else None)
    df = create_features(df)
    df.to_csv(out_path, index=False)
    print("Features saved to", out_path)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='in_path', default='data/clean_crypto.csv')
    parser.add_argument('--out', dest='out_path', default='data/features_crypto.csv')
    args = parser.parse_args()
    main(args.in_path, args.out_path)
