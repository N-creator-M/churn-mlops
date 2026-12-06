"""DAG MLOps : entraînement parallèle, porte qualité, promotion et export du champion."""
import os
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

try:
    from airflow.sdk.exceptions import AirflowFailException
except ImportError:
    from airflow.exceptions import AirflowFailException

PROJET = Path(__file__).resolve().parents[1]
DONNEES = PROJET / "data" / "prepared" / "clients.csv"
SEUIL_AUC = float(os.environ.get("SEUIL_AUC", "0.75"))

CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,  # déclenché à la main
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 1},
    tags=["tp5", "mlops"],
)
def mlops_entrainement():

    @task
    def verifier_donnees() -> str:
        import pandas as pd
        from src.schema import schema_clients
        schema_clients.validate(pd.read_csv(DONNEES), lazy=True)
        print(f"Données valides : {DONNEES}")
        return str(DONNEES)

    @task
    def entrainer_modele(config: dict, data: str) -> dict:
        from src.train import entrainer
        return entrainer(data=data, **config)

    @task
    def porte_qualite(resultats: list) -> list:
        meilleur = max(resultats, key=lambda r: r["auc"])
        print(f"Meilleur modèle : {meilleur['nom']} (auc={meilleur['auc']:.4f}), seuil={SEUIL_AUC}")
        if meilleur["auc"] < SEUIL_AUC:
            raise AirflowFailException(
                f"Porte qualité : meilleure AUC {meilleur['auc']:.4f} < {SEUIL_AUC}, aucune promotion."
            )
        return resultats

    @task
    def promouvoir(resultats: list) -> dict:
        from src.promote import promouvoir_meilleur
        for r in resultats:
            print(f"{r['nom']} : auc={r['auc']:.4f}")
        return promouvoir_meilleur()

    @task
    def exporter(champion: dict) -> str:
        from src.promote import exporter_champion
        print(f"Champion : version {champion['version']} (auc={champion['auc']:.4f})")
        return exporter_champion()

    data = verifier_donnees()
    resultats = entrainer_modele.partial(data=data).expand(config=CONFIGS)
    exporter(promouvoir(porte_qualite(resultats)))


mlops_entrainement()
