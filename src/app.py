"""API REST de prédiction du churn (modèle champion exporté)."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

DOSSIER_MODELE = Path(__file__).resolve().parents[1] / "model"
SEUIL = 0.5
etat: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois, au démarrage de l'API."""
    etat["modele"] = joblib.load(DOSSIER_MODELE / "model.joblib")
    meta = DOSSIER_MODELE / "metadata.json"
    etat["version"] = str(json.loads(meta.read_text())["version"]) if meta.exists() else "inconnue"
    yield


app = FastAPI(title="API churn télécom", version="1.0", lifespan=lifespan)


class Client(BaseModel):
    """Entrée validée : catégories autorisées et bornes numériques."""
    anciennete_mois: int = Field(ge=0, le=120, examples=[3])
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Nord", "Centre", "Sud", "Oriental"]
    charges_mensuelles: float = Field(gt=0, le=2000, examples=[320.0])
    data_go_mois: float = Field(ge=0, le=500, examples=[15.0])
    nb_appels_service_client: int = Field(ge=0, le=50, examples=[5])


class Prediction(BaseModel):
    probabilite_churn: float
    classe: int
    version_modele: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version_modele": etat["version"]}


@app.post("/predict", response_model=Prediction)
def predict(client: Client) -> Prediction:
    X = pd.DataFrame([client.model_dump()])
    proba = float(etat["modele"].predict_proba(X)[0, 1])
    return Prediction(
        probabilite_churn=round(proba, 4),
        classe=int(proba >= SEUIL),
        version_modele=etat["version"],
    )


class Lot(BaseModel):
    """Lot de clients : entre 1 et 1000 par requête."""
    clients: list[Client] = Field(min_length=1, max_length=1000)


@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(lot: Lot) -> list[Prediction]:
    X = pd.DataFrame([c.model_dump() for c in lot.clients])
    probas = etat["modele"].predict_proba(X)[:, 1]
    return [
        Prediction(probabilite_churn=round(float(p), 4), classe=int(p >= SEUIL),
                   version_modele=etat["version"])
        for p in probas
    ]
