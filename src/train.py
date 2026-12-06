"""Entraînement d'un modèle de churn, tracé dans MLflow."""
import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MLFLOW_DIR = Path.home() / "mlflow-tp5"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}")
EXPERIENCE = "churn-telecom"
NOM_MODELE = "churn-model"
DONNEES = "data/prepared/clients.csv"

CIBLE = "churn"
NUMERIQUES = ["anciennete_mois", "charges_mensuelles", "data_go_mois", "nb_appels_service_client"]
CATEGORIELLES = ["contrat", "forfait", "region"]


def configurer_mlflow() -> None:
    """Pointe vers la base mlflow.db et crée l'expérience si besoin."""
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        try:
            mlflow.create_experiment(
                EXPERIENCE, artifact_location=(MLFLOW_DIR / "artifacts").as_uri()
            )
        except mlflow.exceptions.MlflowException:
            pass  # créée entre-temps par une autre tâche
    mlflow.set_experiment(EXPERIENCE)


def construire_modele(model: str, C: float, n_estimators: int, max_depth) -> Pipeline:
    """Standardisation + one-hot, puis régression logistique ou forêt aléatoire."""
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
    elif model == "rf":
        clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )
    else:
        raise ValueError(f"Modèle inconnu : {model}")
    preparation = ColumnTransformer([
        ("num", StandardScaler(), NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
    ])
    return Pipeline([("preparation", preparation), ("clf", clf)])


def entrainer(data: str = DONNEES, model: str = "logreg", C: float = 1.0,
              n_estimators: int = 200, max_depth=None) -> dict:
    """Entraîne un modèle, l'enregistre dans MLflow et au registre."""
    configurer_mlflow()
    df = pd.read_csv(data)
    X, y = df[NUMERIQUES + CATEGORIELLES], df[CIBLE]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = construire_modele(model, C, n_estimators, max_depth)
    if model == "logreg":
        params, nom_run = {"model": model, "C": C}, f"logreg_C{C}"
    else:
        params = {"model": model, "n_estimators": n_estimators, "max_depth": max_depth}
        nom_run = f"rf_{n_estimators}_depth{max_depth}"
    params["data"] = data

    with mlflow.start_run(run_name=nom_run) as run:
        mlflow.log_params(params)
        pipeline.fit(X_train, y_train)

        proba = pipeline.predict_proba(X_test)[:, 1]
        pred = pipeline.predict(X_test)
        metriques = {
            "auc": roc_auc_score(y_test, proba),
            "f1": f1_score(y_test, pred),
            "accuracy": accuracy_score(y_test, pred),
        }
        mlflow.log_metrics(metriques)

        signature = infer_signature(X_train, pipeline.predict(X_train))
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            registered_model_name=NOM_MODELE,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    print(f"{nom_run} : " + ", ".join(f"{k}={v:.3f}" for k, v in metriques.items()))
    return {"run_id": run.info.run_id, "nom": nom_run, **metriques}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DONNEES)
    p.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--max-depth", type=int, default=None)
    a = p.parse_args()
    entrainer(a.data, a.model, a.C, a.n_estimators, a.max_depth)