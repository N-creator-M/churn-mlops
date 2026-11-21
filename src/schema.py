"""Contrat de données : ce que doivent respecter des données clients propres."""
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

schema_clients = DataFrameSchema(
    {
        "client_id": Column(str, unique=True),
        "anciennete_mois": Column(int, Check.ge(0)),
        "contrat": Column(str, Check.isin(["Mensuel", "Annuel", "Biennal"])),
        "forfait": Column(str, Check.isin(["Prepaye", "Postpaye", "Pro"])),
        "region": Column(str, Check.isin(["Nord", "Centre", "Sud", "Oriental"])),
        "charges_mensuelles": Column(float, Check.gt(0)),
        "data_go_mois": Column(float, Check.ge(0)),
        "nb_appels_service_client": Column(int, Check.ge(0)),
        "churn": Column(int, Check.isin([0, 1])),
    },
    strict=True,  # aucune colonne en trop
)

if __name__ == "__main__":
    df = pd.read_csv("data/raw/clients.csv")
    try:
        schema_clients.validate(df, lazy=True)
        print("Données conformes au contrat.")
    except pa.errors.SchemaErrors as err:
        print("Règles violées (nombre de cas) :")
        print(err.failure_cases.groupby(["column", "check"]).size())