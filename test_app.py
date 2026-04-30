import joblib
import pandas as pd
import numpy as np

def test_loading():
    print("Testing model loading...")
    try:
        model = joblib.load("model.pkl")
        columns = joblib.load("columns.pkl")
        print(f"Success: Loaded model.pkl and columns.pkl ({len(columns)} columns)")
    except Exception as e:
        print(f"Error loading Mat model: {e}")

    try:
        model_por = joblib.load("model_por.pkl")
        columns_por = joblib.load("columns_por.pkl")
        print(f"Success: Loaded model_por.pkl and columns_por.pkl ({len(columns_por)} columns)")
    except Exception as e:
        print(f"Error loading Por model: {e}")

if __name__ == "__main__":
    test_loading()
