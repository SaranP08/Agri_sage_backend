import joblib
import os

MODEL_PATH = os.path.join("model", "model_GBR_custom.pkl")
ENCODER_PATH = os.path.join("model", "encoders.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")

def load_model():
    return joblib.load(MODEL_PATH)

def load_encoder():
    return joblib.load(ENCODER_PATH)

def load_scaler():
    return joblib.load(SCALER_PATH)
