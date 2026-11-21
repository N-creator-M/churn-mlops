"""Logique de préparation des données clients."""
import pandas as pd

COLONNES_NUMERIQUES = ["charges_mensuelles", "data_go_mois"]


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Fonction pure : renvoie une copie nettoyée, sans modifier df."""
    propre = df.drop_duplicates(subset="client_id").copy()
    for col in COLONNES_NUMERIQUES:
        propre.loc[propre[col] < 0, col] = float("nan")          # négatifs → manquants
        propre[col] = propre[col].fillna(propre[col].median())   # imputation médiane
    return propre.reset_index(drop=True)