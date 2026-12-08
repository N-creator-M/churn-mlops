"""DAG MLOps : surveillance hebdomadaire, décision, alerte et réentraînement prudent."""
import pendulum
from airflow.sdk import Param, dag, get_current_context, task


@dag(
    dag_id="mlops_surveillance",
    schedule="@weekly",
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    params={
        "drift": Param(0.0, type="number", minimum=0, maximum=2,
                       description="0 = même population, 1 = clients qui dépensent et appellent plus"),
        "seed": Param(2026, type="integer", description="graine du lot simulé"),
    },
    tags=["tp7", "mlops"],
)
def mlops_surveillance():

    @task
    def collecter() -> str:
        from src.monitor import collecter_lot
        p = get_current_context()["params"]
        return collecter_lot(float(p["drift"]), int(p["seed"]))

    @task
    def derive(chemin_lot: str) -> dict:
        from src.monitor import analyser_derive
        return analyser_derive(chemin_lot)

    @task
    def performance(chemin_lot: str) -> dict:
        from src.monitor import auc_champion_sur_lot
        return auc_champion_sur_lot(chemin_lot)

    @task.branch
    def decider(resultat_derive: dict, perf: dict) -> list[str]:
        from src.monitor import decider as regle
        bilan = regle(resultat_derive["part_derive"], perf)
        return ["reentrainer", "alerter"] if bilan["reentrainer"] else ["rien_a_faire"]

    @task
    def alerter() -> str:
        """Bonus : écrit une alerte quand le DAG décide de réentraîner."""
        import json
        from datetime import datetime, timezone
        from src.monitor import DOSSIER_RAPPORTS
        bilan = json.loads((DOSSIER_RAPPORTS / "bilan.json").read_text())
        ligne = (f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC] ALERTE réentraînement "
                 f"(run {get_current_context()['run_id']}) : {'; '.join(bilan['raisons'])}\n")
        with open(DOSSIER_RAPPORTS / "alertes.log", "a", encoding="utf-8") as f:
            f.write(ligne)
        print(ligne.strip())
        return ligne

    @task
    def reentrainer(chemin_lot: str) -> int:
        from src.reentrainement import reentrainer as entrainer_challenger
        return entrainer_challenger(chemin_lot)

    @task
    def comparer_promouvoir(version: int, chemin_lot: str) -> dict:
        from src.reentrainement import comparer_et_promouvoir
        return comparer_et_promouvoir(version, chemin_lot)

    @task
    def exporter(resultat: dict) -> str:
        from src.promote import exporter_champion
        return exporter_champion()

    @task
    def rien_a_faire() -> None:
        print("Aucun seuil dépassé : le champion reste en place.")

    lot = collecter()
    choix = decider(derive(lot), performance(lot))
    version = reentrainer(lot)
    choix >> [version, alerter(), rien_a_faire()]
    exporter(comparer_promouvoir(version, lot))


mlops_surveillance()
