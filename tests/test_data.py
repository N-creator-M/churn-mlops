import pandas as pd
import pandera.pandas as pa
import pytest

from src.pipeline import nettoyer
from src.schema import schema_clients

FICHIER_BRUT = "data/raw/clients.csv"


@pytest.fixture
def brut():
    return pd.read_csv(FICHIER_BRUT)


def test_donnees_brutes_violent_le_contrat(brut):
    with pytest.raises(pa.errors.SchemaErrors):
        schema_clients.validate(brut, lazy=True)


def test_donnees_nettoyees_respectent_le_contrat(brut):
    schema_clients.validate(nettoyer(brut), lazy=True)


def test_taux_de_churn_realiste(brut):
    taux = nettoyer(brut)["churn"].mean()
    assert 0.10 <= taux <= 0.60