import joblib, os, json
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
def load_model(path):
    return joblib.load(path)
def regression_metrics(y_true, y_pred):
    return {
        'rmse': float(mean_squared_error(y_true, y_pred, squared=False)),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'r2': float(r2_score(y_true, y_pred))
    }
