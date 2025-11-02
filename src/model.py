from sklearn.ensemble import RandomForestClassifier
import joblib
from pathlib import Path

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "model.pkl"

def build_model(random_state: int = 42):
    model = RandomForestClassifier(n_estimators=120, random_state=random_state)
    return model

def save_model(model):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model bulunamadı. Önce `python -m src.train` çalıştır.")
    return joblib.load(MODEL_PATH)
