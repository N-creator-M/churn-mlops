"""Surveillance du modèle : nouveaux lots, dérive des données, performance et décision."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.generate_data import generate
from src.pipeline import nettoyer

PROJET = Path(__file__).resolve().parents[1]
REFERENCE = PROJET / "data" / "prepared" / "clients.csv"
DOSSIER_LOTS = PROJET / "data" / "lots"
DOSSIER_RAPPORTS = PROJET / "reports"

NUMERIQUES = ["anciennete_mois", "charges_mensuelles", "data_go_mois", "nb_appels_service_client"]
CATEGORIELLES = ["contrat", "forfait", "region"]
VARIABLES = NUMERIQUES + CATEGORIELLES

SEUIL_DERIVE = 0.30   # réentraîner si plus de 30 % des variables dérivent
SEUIL_BAISSE = 0.05   # ... ou si l'AUC perd plus de 0,05


def collecter_lot(drift: float = 0.0, seed: int = 2026, n: int = 2000) -> str:
    """Simule un nouveau lot de clients, le nettoie et l'enregistre."""
    lot = nettoyer(generate(n, seed, drift))
    DOSSIER_LOTS.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_LOTS / f"lot_drift{drift}_seed{seed}.csv"
    lot.to_csv(chemin, index=False)
    print(f"Lot collecté : {len(lot)} clients (drift={drift}) -> {chemin}")
    return str(chemin)


def analyser_derive(chemin_lot: str, sortie: Path = DOSSIER_RAPPORTS / "derive.html") -> dict:
    """Compare le lot aux données d'entraînement avec DataDriftPreset."""
    reference = pd.read_csv(REFERENCE)[VARIABLES]
    courant = pd.read_csv(chemin_lot)[VARIABLES]
    resultat = Report([DataDriftPreset()]).run(current_data=courant, reference_data=reference)

    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    resultat.save_html(str(sortie))

    part, colonnes = 0.0, []
    for m in resultat.dict()["metrics"]:
        nom, valeur = m["metric_name"], m["value"]
        if nom.startswith("DriftedColumnsCount"):
            part = float(valeur["share"])
        elif nom.startswith("ValueDrift") and float(valeur) > m["config"]["threshold"]:
            colonnes.append(m["config"]["column"])

    print(f"Part de variables en dérive : {part:.0%} -> {colonnes}")
    print(f"Rapport : {sortie}")
    return {"part_derive": part, "colonnes_en_derive": colonnes}


def auc_champion_sur_lot(chemin_lot: str) -> dict:
    """AUC du champion à l'entraînement vs AUC sur le lot (étiquettes reçues un mois plus tard)."""
    import mlflow.sklearn
    from mlflow import MlflowClient
    from sklearn.metrics import roc_auc_score

    from src.train import NOM_MODELE, configurer_mlflow

    configurer_mlflow()
    client = MlflowClient()
    version = client.get_model_version_by_alias(NOM_MODELE, "champion")
    auc_reference = client.get_run(version.run_id).data.metrics["auc"]
    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@champion")

    lot = pd.read_csv(chemin_lot)
    auc_lot = roc_auc_score(lot["churn"], modele.predict_proba(lot[VARIABLES])[:, 1])
    perf = {
        "version_champion": int(version.version),
        "auc_reference": round(float(auc_reference), 4),
        "auc_lot": round(float(auc_lot), 4),
        "baisse_auc": round(float(auc_reference - auc_lot), 4),
        "taux_churn_lot": round(float(lot["churn"].mean()), 4),
    }
    print(f"Champion v{perf['version_champion']} : AUC entraînement={perf['auc_reference']}, "
          f"AUC lot={perf['auc_lot']} (baisse={perf['baisse_auc']})")
    return perf


def decider(part_derive: float, perf: dict, sortie: Path = DOSSIER_RAPPORTS / "bilan.json") -> dict:
    """Règle de décision ; écrit le bilan dans reports/bilan.json."""
    raisons = []
    if part_derive > SEUIL_DERIVE:
        raisons.append(f"dérive : {part_derive:.0%} des variables > {SEUIL_DERIVE:.0%}")
    if perf["baisse_auc"] > SEUIL_BAISSE:
        raisons.append(f"performance : AUC en baisse de {perf['baisse_auc']:.3f} > {SEUIL_BAISSE}")

    bilan = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "part_derive": round(part_derive, 4),
        **perf,
        "reentrainer": bool(raisons),
        "raisons": raisons or ["aucun seuil dépassé"],
    }
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(bilan, indent=2, ensure_ascii=False))
    print(f"Décision : {'RÉENTRAÎNER' if bilan['reentrainer'] else 'rien à faire'} -> {bilan['raisons']}")
    return bilan


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--drift", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    lot = collecter_lot(a.drift, a.seed)
    derive = analyser_derive(lot, DOSSIER_RAPPORTS / f"derive_drift{a.drift}.html")
    perf = auc_champion_sur_lot(lot)
    decider(derive["part_derive"], perf, DOSSIER_RAPPORTS / f"bilan_drift{a.drift}.json")
