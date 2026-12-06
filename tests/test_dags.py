"""Vérifie que tous les DAGs du dossier dags/ se chargent sans erreur."""
import os
from pathlib import Path

import pytest

os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "False")  # avant l'import d'Airflow
pytest.importorskip("airflow")

try:
    from airflow.dag_processing.dagbag import DagBag
except ImportError:
    from airflow.models import DagBag

DOSSIER_DAGS = Path(__file__).resolve().parents[1] / "dags"


def test_dags_sans_erreur_import():
    bag = DagBag(dag_folder=str(DOSSIER_DAGS))
    assert bag.import_errors == {}, f"Erreurs d'import : {bag.import_errors}"
    assert {"dataops_preparation", "mlops_entrainement"} <= set(bag.dag_ids)
