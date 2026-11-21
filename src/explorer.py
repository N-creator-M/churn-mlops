import pandas as pd

df = pd.read_csv("data/raw/clients.csv")

print("Nombre de lignes :", len(df))
print("client_id en double :", df["client_id"].duplicated().sum())
print("\nValeurs manquantes par colonne :")
print(df.isna().sum())
print("\ndata_go_mois négatifs :", (df["data_go_mois"] < 0).sum())
print(f"\nTaux de churn : {df['churn'].mean():.1%}")