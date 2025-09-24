# quick_run.py: run the pipeline end-to-end using synthetic data if real data is missing
import os, subprocess
os.makedirs('data', exist_ok=True)
print('Running preprocessing (may generate synthetic data)...')
subprocess.run(['python','scripts/preprocess.py','--raw','data/crypto.csv','--out','data/clean_crypto.csv'])
print('Running feature engineering...')
subprocess.run(['python','scripts/feature_engineering.py','--in','data/clean_crypto.csv','--out','data/features_crypto.csv'])
print('Training model...')
subprocess.run(['python','scripts/train.py','--features','data/features_crypto.csv','--output_dir','output'])
print('Evaluation...')
subprocess.run(['python','scripts/evaluate.py','--features','data/features_crypto.csv','--model','output/rf_model.joblib','--out_dir','output/eval'])
print('Done. Check output/ for model and metrics.')
