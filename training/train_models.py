# training/train_models.py
# Run this separately: python training/train_models.py

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
n_samples = 2000

# Synthetic data generation (same as before)
data = pd.DataFrame({
    'start_hour': np.random.randint(6, 24, n_samples),
    'duration_min': np.random.randint(30, 300, n_samples),
    'subject_difficulty': np.random.randint(1, 6, n_samples),
    'distraction_level': np.random.randint(1, 6, n_samples),
    'sleep_hours': np.random.uniform(4, 11, n_samples),
    'previous_day_study_h': np.random.uniform(0, 12, n_samples),
    'mood_before': np.random.randint(1, 6, n_samples),
})

data['hour_sin'] = np.sin(2 * np.pi * data['start_hour'] / 24)
data['hour_cos'] = np.cos(2 * np.pi * data['start_hour'] / 24)

# Productivity & burnout logic (same realistic formula)
base_prod = (
    50 + 20 * (data['mood_before'] / 5) + 18 * (data['sleep_hours'] / 10)
    + 15 * np.cos(2 * np.pi * (data['start_hour'] - 10) / 24)
    + 10 * np.cos(2 * np.pi * (data['start_hour'] - 19) / 24)
    - 15 * (data['distraction_level'] / 5) - 8 * (data['subject_difficulty'] / 5)
    - 7 * (data['duration_min'] / 300)
)
data['productivity_score'] = np.clip(base_prod + np.random.normal(0, 9, n_samples), 0, 100)

burnout_factors = (
    (data['duration_min'] > 180) * 0.35 + (data['sleep_hours'] < 6) * 0.4
    + (data['distraction_level'] > 3) * 0.2 + (data['previous_day_study_h'] > 8) * 0.25
    + np.random.uniform(0, 0.25, n_samples)
)
data['burnout'] = (burnout_factors > 0.65).astype(int)

# Rolling features
# Rolling features
data['prod_last1'] = data['productivity_score'].shift(1)
data['prod_last2'] = data['productivity_score'].shift(2)
data['prod_last3'] = data['productivity_score'].shift(3)
data['prod_rolling_mean'] = data[['prod_last1', 'prod_last2', 'prod_last3']].mean(axis=1)
data['prod_trend'] = data['prod_last1'] - data['prod_last3']

data['prod_rolling_mean'] = data['prod_rolling_mean'].fillna(data['productivity_score'].mean())
data['prod_trend'] = data['prod_trend'].fillna(0)

FEATURES = [
    'hour_sin', 'hour_cos', 'duration_min', 'subject_difficulty',
    'distraction_level', 'sleep_hours', 'previous_day_study_h', 'mood_before',
    'prod_rolling_mean', 'prod_trend'
]

X = data[FEATURES]
y_prod = data['productivity_score']
y_burn = data['burnout']

# Train-test split
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train_prod = y_prod[:train_size]
y_train_burn = y_burn[:train_size]

# Scale
scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)

# Models
prod_model = RandomForestRegressor(n_estimators=400, random_state=42, max_depth=12)
prod_model.fit(X_train_scaled, y_train_prod)

burnout_model = LogisticRegression(class_weight='balanced', max_iter=1000)
burnout_model.fit(X_train_scaled, y_train_burn)

recent_burnout = y_train_burn.tail(100).mean()
contamination = max(0.05, min(0.3, recent_burnout * 1.5))
anomaly_model = IsolationForest(contamination=contamination, random_state=42)
anomaly_model.fit(X_train_scaled)

# Save models
os.makedirs("../models", exist_ok=True)
joblib.dump(scaler, "../models/scaler.pkl")
joblib.dump(prod_model, "../models/prod_model.pkl")
joblib.dump(burnout_model, "../models/burnout_model.pkl")
joblib.dump(anomaly_model, "../models/anomaly_model.pkl")

print("Models trained and saved to ../models/")