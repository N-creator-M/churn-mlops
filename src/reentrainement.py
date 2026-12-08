"""Réentraînement prudent : challenger entraîné sur les anciennes données + la 1re moitié du lot,
comparé au champion sur la 2de moitié, que ni l'un ni l'autre n'a vue."""
import json
from pathlib import Path

import pandas as pd

from src.monitor import DOSSIER_LOTS, DOSSIER_RAPPORTS, REFERENCE, VARIABLES


def _moities(chemin_lot: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    lot = pd.read_csv(chemin_lot)
    milieu = len(lot) // 2
    return lot.iloc[:milieu], lot.iloc[milieu:]


def reentrainer(chemin_lot: str) -> int:
    """Entraîne un challenger (mêmes hyperparamètres que le champion) et renvoie sa version."""
    from mlflow import MlflowClient

    from src.train import NOM_MODELE, configurer_mlflow, entrainer

    premiere_moitie, _ = _moities(chemin_lot)
    donnees = pd.concat([pd.read_csv(REFERENCE), premiere_moitie], ignore_index=True)
    chemin = DOSSIER_LOTS / f"entrainement_{Path(chemin_lot).stem}.csv"
    donnees.to_csv(chemin, index=False)

    configurer_mlflow()
    client = MlflowClient()
    champion = client.get_model_version_by_alias(NOM_MODELE, "champion")
    p = client.get_run(champion.run_id).data.params
    if p["model"] == "logreg":
        config = {"model": "logreg", "C": float(p["C"])}
    else:
        profondeur = None if p["max_depth"] in ("None", "") else int(p["max_depth"])
        config = {"model": "rf", "n_estimators": int(p["n_estimators"]), "max_depth": profondeur}

    resultat = entrainer(data=str(chemin), **config)
    version = int(client.search_model_versions(f"run_id='{resultat['run_id']}'")[0].version)
    print(f"Challenger v{version} entraîné sur {len(donnees)} clients ({config})")
    return version


def comparer_et_promouvoir(version_challenger: int, chemin_lot: str) -> dict:
    """Évalue champion et challenger sur la 2de moitié du lot ; déplace l'alias si le challenger gagne."""
    import mlflow.sklearn
    from mlflow import MlflowClient
    from sklearn.metrics import roc_auc_score

    from src.train import NOM_MODELE, configurer_mlflow

    configurer_mlflow()
    client = MlflowClient()
    _, seconde_moitie = _moities(chemin_lot)
    X, y = seconde_moitie[VARIABLES], seconde_moitie["churn"]

    version_champion = int(client.get_model_version_by_alias(NOM_MODELE, "champion").version)
    champion = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@champion")
    challenger = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}/{version_challenger}")
    auc_champion = float(roc_auc_score(y, champion.predict_proba(X)[:, 1]))
    auc_challenger = float(roc_auc_score(y, challenger.predict_proba(X)[:, 1]))

    promu = auc_challenger > auc_champion
    if promu:
        client.set_registered_model_alias(NOM_MODELE, "champion", version_challenger)

    resultat = {
        "evaluation": f"seconde moitié du lot ({len(seconde_moitie)} clients jamais vus)",
        "champion": {"version": version_champion, "auc": round(auc_champion, 4)},
        "challenger": {"version": version_challenger, "auc": round(auc_challenger, 4)},
        "promu": promu,
        "champion_final": version_challenger if promu else version_champion,
    }
    DOSSIER_RAPPORTS.mkdir(parents=True, exist_ok=True)
    (DOSSIER_RAPPORTS / "comparaison.json").write_text(json.dumps(resultat, indent=2, ensure_ascii=False))
    print(f"Champion v{version_champion} : AUC={auc_champion:.4f} | "
          f"Challenger v{version_challenger} : AUC={auc_challenger:.4f} -> "
          f"{'challenger PROMU' if promu else 'champion conservé'}")
    return resultat


if __name__ == "__main__":
    import argparse

    from src.monitor import collecter_lot

    p = argparse.ArgumentParser()
    p.add_argument("--drift", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    lot = collecter_lot(a.drift, a.seed)
    comparer_et_promouvoir(reentrainer(lot), lot)
