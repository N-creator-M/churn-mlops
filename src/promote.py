"""Registre MLflow : promouvoir puis exporter le meilleur modèle."""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.train import NOM_MODELE, configurer_mlflow

ALIAS = "champion"
DOSSIER = Path(__file__).resolve().parents[1] / "model"


def promouvoir_meilleur() -> dict:
    """Donne l'alias 'champion' à la version de meilleure AUC."""
    configurer_mlflow()
    client = MlflowClient()
    meilleure, meilleure_auc = None, -1.0
    for version in client.search_model_versions(f"name='{NOM_MODELE}'"):
        auc = client.get_run(version.run_id).data.metrics.get("auc")
        print(f"version {version.version} : auc={auc:.3f}")
        if auc is not None and auc > meilleure_auc:
            meilleure, meilleure_auc = version, auc
    client.set_registered_model_alias(NOM_MODELE, ALIAS, meilleure.version)
    print(f"-> alias '{ALIAS}' donné à la version {meilleure.version} (auc={meilleure_auc:.3f})")
    return {"version": int(meilleure.version), "auc": meilleure_auc}


def exporter_champion(dossier: Path = DOSSIER) -> str:
    """Sauvegarde le champion en joblib, avec sa version et son AUC."""
    configurer_mlflow()
    client = MlflowClient()
    version = client.get_model_version_by_alias(NOM_MODELE, ALIAS)
    auc = client.get_run(version.run_id).data.metrics.get("auc")
    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@{ALIAS}")
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, dossier / "model.joblib")
    (dossier / "metadata.json").write_text(
        json.dumps({"nom": NOM_MODELE, "version": version.version, "auc": auc}, indent=2)
    )
    print(f"Champion v{version.version} exporté : {dossier / 'model.joblib'}")
    return str(dossier / "model.joblib")


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
