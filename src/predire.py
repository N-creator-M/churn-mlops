"""Charge le modèle champion depuis le registre et prédit le churn de 3 clients."""
import mlflow.sklearn
import pandas as pd

from src.train import CATEGORIELLES, DONNEES, NOM_MODELE, NUMERIQUES, configurer_mlflow

configurer_mlflow()
modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@champion")

clients = pd.read_csv(DONNEES).sample(3, random_state=7)
X = clients[NUMERIQUES + CATEGORIELLES]
clients["proba_churn"] = modele.predict_proba(X)[:, 1].round(3)

print(clients[["client_id", "anciennete_mois", "contrat", "charges_mensuelles",
               "nb_appels_service_client", "churn", "proba_churn"]].to_string(index=False))
