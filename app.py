import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Anime Cluster API")
pipe = joblib.load("anime_kmeans_pipeline.joblib")
COLS = ["score", "popularity", "members", "episodes"]

class AnimeFeatures(BaseModel):
    score: float
    popularity: float
    members: float
    episodes: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(item: AnimeFeatures):
    X = pd.DataFrame([item.model_dump()], columns=COLS)
    return {"cluster": int(pipe.predict(X)[0])}
