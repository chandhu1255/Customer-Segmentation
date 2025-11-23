import numpy as np
from sklearn.preprocessing import StandardScaler
from src.data_loader import load_data
from src.config import FEATURES

def preprocess_data(data):
    X=data[FEATURES].copy()
    scaler=StandardScaler()
    x_scaled=scaler.fit_transform(X)
    print(f"Data scaled. Shape: {x_scaled.shape}")
    return x_scaled, scaler