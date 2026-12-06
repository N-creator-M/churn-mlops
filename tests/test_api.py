"""Tests de l'API de prédiction (TestClient, sans serveur réel)."""
import pytest
from fastapi.testclient import TestClient

from src.app import app

CLIENT_A_RISQUE = {
    "anciennete_mois": 3, "contrat": "Mensuel", "forfait": "Prepaye", "region": "Nord",
    "charges_mensuelles": 320, "data_go_mois": 15, "nb_appels_service_client": 5,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # le "with" déclenche le chargement du modèle (lifespan)
        yield c


def test_health_repond(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_probabilite_entre_0_et_1(client):
    r = client.post("/predict", json=CLIENT_A_RISQUE)
    assert r.status_code == 200
    assert 0.0 <= r.json()["probabilite_churn"] <= 1.0


def test_client_recent_mensuel_5_appels_a_risque(client):
    r = client.post("/predict", json=CLIENT_A_RISQUE)
    assert r.json()["classe"] == 1


def test_contrat_inconnu_renvoie_422(client):
    r = client.post("/predict", json={**CLIENT_A_RISQUE, "contrat": "Hebdo"})
    assert r.status_code == 422


def test_predict_batch(client):
    fidele = {**CLIENT_A_RISQUE, "anciennete_mois": 70, "contrat": "Biennal",
              "nb_appels_service_client": 0, "charges_mensuelles": 80}
    r = client.post("/predict_batch", json={"clients": [CLIENT_A_RISQUE, fidele]})
    assert r.status_code == 200
    classes = [p["classe"] for p in r.json()]
    assert classes == [1, 0]


def test_predict_batch_vide_renvoie_422(client):
    r = client.post("/predict_batch", json={"clients": []})
    assert r.status_code == 422
