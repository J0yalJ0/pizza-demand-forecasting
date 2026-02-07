import pandas as pd
from src.utils.config import DATA_PATH, FEATURE_PATH

def build_features():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["date"])
    df.to_csv(FEATURE_PATH, index=False)
    print("✅ Features built")

if __name__ == "__main__":
    build_features()
