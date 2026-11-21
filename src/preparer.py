"""Étape de préparation exécutable par DVC : nettoyer puis valider."""
import sys
from pathlib import Path

import pandas as pd

from src.pipeline import nettoyer
from src.schema import schema_clients

entree, sortie = sys.argv[1], sys.argv[2]
df = nettoyer(pd.read_csv(entree))
schema_clients.validate(df, lazy=True)
Path(sortie).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(sortie, index=False)
print(f"{len(df)} lignes préparées -> {sortie}")