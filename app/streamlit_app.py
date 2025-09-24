import sys
import os

# Add parent directory to Python path so 'utils' can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
from utils.model_utils import load_model

# Streamlit page setup
st.set_page_config(page_title='Crypto Liquidity Predictor', layout='wide')
st.title('Cryptocurrency Liquidity Predictor (Demo)')
st.markdown('Upload `features_csv` (from scripts/feature_engineering) or use synthetic demo data.')

# File uploader
uploaded = st.file_uploader('Upload features CSV', type=['csv'])
if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    st.info('No CSV uploaded — using a small synthetic sample for demo.')
    n = 500
    df = pd.DataFrame({
        'timestamp': pd.date_range('2016-01-01', periods=n, freq='H'),
        'price': np.cumsum(np.random.randn(n)) + 100,
        'volume': np.abs(np.random.randn(n) * 1000 + 2000),
        'liquidity': np.random.rand(n)
    })
    st.write('Synthetic sample (first 5 rows):')
    st.dataframe(df.head())

# Model path input
model_path = st.text_input(
    'Model path (e.g., output/rf_model.joblib or output/lgb_model.txt)',
    value='output/rf_model.joblib'
)

# Prediction button
if st.button('Predict using saved model'):
    if not os.path.exists(model_path):
        st.error('Model file not found. Run scripts/train.py first.')
    else:
        model = load_model(model_path)
        X = df.drop(columns=['liquidity', 'timestamp'], errors='ignore')
        try:
            y_pred = model.predict(X)
            st.line_chart(y_pred[:200])
            st.write('Predictions (first 20 rows):')
            st.dataframe(pd.DataFrame(y_pred[:20], columns=['Predicted Liquidity']))
            st.success('Predictions generated successfully.')
        except AttributeError:
            st.error('The loaded model does not have a `predict` method.')
