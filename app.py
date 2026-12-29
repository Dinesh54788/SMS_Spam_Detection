import cloudpickle
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pathlib import Path
from fastapi.responses import FileResponse

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    with open("model.pkl", "rb") as f:
        ml_models["pipeline"] = cloudpickle.load(f)
    yield
    ml_models.clear()

app = FastAPI(title="SMS Spam Detection API", lifespan=lifespan)

class SMSRequest(BaseModel):
    message: str = Field(..., min_length=1, example="CONGRATS! You won Rs. 50,000! Click http://bit.ly")

class PredictionResponse(BaseModel):
    message: str
    is_spam: bool
    label: str
    confidence: float

@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(Path(__file__).with_name("index.html"))

@app.get("/health")
def health_check():
    return {"status": "ok", "pipeline_loaded": "pipeline" in ml_models}

@app.post("/predict", response_model=PredictionResponse)
def predict_spam(payload: SMSRequest):
    pipeline = ml_models.get("pipeline")
    if not pipeline:
        raise HTTPException(status_code=503, detail="Model pipeline not loaded")

    pred = int(pipeline.predict([payload.message])[0])
    probs = pipeline.predict_proba([payload.message])[0]
    confidence = round(float(probs[pred]) * 100, 2)

    return PredictionResponse(
        message=payload.message,
        is_spam=bool(pred == 1),
        label="spam" if pred == 1 else "ham",
        confidence=confidence
    )
