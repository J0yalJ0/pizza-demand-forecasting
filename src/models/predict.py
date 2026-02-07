import pandas as pd
import joblib
from src.utils.config import XGB_MODEL_PATH

model = joblib.load(XGB_MODEL_PATH)

sample = pd.DataFrame([{
    "hour": 18,
    "day_of_week": 5,
    "is_weekend": 1,
    "temperature": 14,
    "rain": 1,
    "promotion": 1,
    "prev_hour_orders": 130
}])

prediction = model.predict(sample)[0]
print(f"🍕 Expected orders: {int(prediction)} (6–7 PM)")
