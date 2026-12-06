"""DAG DataOps : extraire → nettoyer → valider → publier."""
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parents[1]
BRUT = PROJET / "data" / "raw" / "clients.csv"
INTERIM = PROJET / "data" / "interim"
PUBLIE = PROJET / "data" / "processed" / "clients_propres.csv"


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},
    tags=["tp4", "dataops"],
)
def dataops_preparation():

    @task
    def extraire() -> str:
        import pandas as pd
        INTERIM.mkdir(parents=True, exist_ok=True)
        cible = INTERIM / "clients_brut.csv"
        df = pd.read_csv(BRUT)
        df.to_csv(cible, index=False)
        print(f"{len(df)} lignes extraites")
        return str(cible)

    @task
    def nettoyer_donnees(chemin: str) -> str:
        import pandas as pd
        from src.pipeline import nettoyer
        df = nettoyer(pd.read_csv(chemin))
        cible = INTERIM / "clients_nettoyes.csv"
        df.to_csv(cible, index=False)
        print(f"{len(df)} lignes après nettoyage")
        return str(cible)

    @task
    def valider_donnees(chemin: str) -> str:
        import pandas as pd
        from src.schema import schema_clients
        schema_clients.validate(pd.read_csv(chemin), lazy=True)
        print("Contrat de données respecté")
        return chemin

    @task
    def publier(chemin: str) -> str:
        import pandas as pd
        PUBLIE.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(chemin).to_csv(PUBLIE, index=False)
        print(f"Données publiées : {PUBLIE}")
        return str(PUBLIE)

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()