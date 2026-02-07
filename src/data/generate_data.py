import pandas as pd
import numpy as np
from src.utils.config import DATA_PATH

np.random.seed(42)

def generate_data():
    dates = pd.date_range("2024-01-01", periods=365, freq="D")
    records = []
    prev_orders = 100

    for date in dates:
        for hour in range(24):
            day_of_week = date.weekday()
            is_weekend = 1 if day_of_week >= 5 else 0

            temperature = np.random.normal(15, 5)
            rain = np.random.binomial(1, 0.3)
            promotion = np.random.binomial(1, 0.2)

            base = 80
            if 18 <= hour <= 21:
                base += 60
            if is_weekend:
                base += 40
            if promotion:
                base += 30
            if rain:
                base += 10

            orders = int(base + np.random.normal(0, 15))

            records.append([
                date, hour, day_of_week, is_weekend,
                temperature, rain, promotion,
                prev_orders, orders
            ])

            prev_orders = orders

    df = pd.DataFrame(records, columns=[
        "date", "hour", "day_of_week", "is_weekend",
        "temperature", "rain", "promotion",
        "prev_hour_orders", "orders"
    ])

    df.to_csv(DATA_PATH, index=False)
    print("✅ Raw data generated")

if __name__ == "__main__":
    generate_data()
