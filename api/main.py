# api/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from inference.predictor import StudySensePredictor
import uvicorn

app = FastAPI(title="StudySense AI API", version="1.0")

predictor = StudySensePredictor(model_path="../models")

class UserState(BaseModel):
    duration_min: int = 90
    subject_difficulty: int = 3
    distraction_level: int = 2
    sleep_hours: float = 7.5
    previous_day_study_h: float = 5.0
    mood_before: int = 4
    prod_rolling_mean: float = 75.0
    prod_trend: float = 0.0
    risk_tolerance: float = 0.35

class PredictionRequest(BaseModel):
    user_state: UserState
    hour: int

@app.post("/predict")
def predict_endpoint(req: PredictionRequest):
    return predictor.predict(req.user_state.dict(), req.hour)

@app.post("/best-hour")
def best_hour_endpoint(user_state: UserState):
    return predictor.predict_best_hour(user_state.dict())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)