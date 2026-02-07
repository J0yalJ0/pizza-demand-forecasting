import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from src.utils.config import FEATURE_PATH, XGB_MODEL_PATH, RANDOM_STATE

df = pd.read_csv(FEATURE_PATH)

X = df.drop(columns=["orders"])
y = df["orders"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
print(f"XGBoost MAE: {mae:.2f}")

joblib.dump(model, XGB_MODEL_PATH)
print("✅ XGBoost saved")
