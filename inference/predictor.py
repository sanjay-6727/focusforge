# inference/predictor.py
import joblib
import numpy as np
import pandas as pd
import os

FEATURES = [
    'hour_sin', 'hour_cos', 'duration_min', 'subject_difficulty',
    'distraction_level', 'sleep_hours', 'previous_day_study_h', 'mood_before',
    'prod_rolling_mean', 'prod_trend'
]

class StudySensePredictor:
    def __init__(self, model_path="models"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Models not found in {model_path}")
        self.scaler = joblib.load(f"{model_path}/scaler.pkl")
        self.prod_model = joblib.load(f"{model_path}/prod_model.pkl")
        self.burnout_model = joblib.load(f"{model_path}/burnout_model.pkl")
        self.anomaly_model = joblib.load(f"{model_path}/anomaly_model.pkl")

    def _build_input(self, user_state, hour):
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        row = [
            hour_sin, hour_cos,
            user_state['duration_min'],
            user_state['subject_difficulty'],
            user_state['distraction_level'],
            user_state['sleep_hours'],
            user_state['previous_day_study_h'],
            user_state['mood_before'],
            user_state['prod_rolling_mean'],
            user_state['prod_trend']
        ]
        return pd.DataFrame([row], columns=FEATURES)

    def predict(self, user_state: dict, hour: int) -> dict:
        input_df = self._build_input(user_state, hour)
        input_scaled = self.scaler.transform(input_df)

        prod = float(self.prod_model.predict(input_scaled)[0])
        burnout_prob = float(self.burnout_model.predict_proba(input_scaled)[0, 1])
        anomaly = self.anomaly_model.predict(input_scaled)[0] == -1
        high_risk = burnout_prob > user_state.get('risk_tolerance', 0.35)

        return {
            "hour": hour,
            "productivity": round(prod, 1),
            "burnout_risk": round(burnout_prob, 3),
            "high_risk": high_risk,
            "anomaly": anomaly
        }

    def predict_best_hour(self, user_state: dict) -> dict:
        hours = range(6, 24)
        results = [self.predict(user_state, h) for h in hours]
        best = max(results, key=lambda x: x['productivity'])
        return best