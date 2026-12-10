import pandas as pd

ORIGINALAIS_FAILS = "dati/data.csv"
TIRAIS_FAILS = "tirs.csv"

dati = pd.read_csv(ORIGINALAIS_FAILS)
rindas_sakuma = len(dati)

print("=== Problēmas pirms tīrīšanas ===")
print(f"Rindas sākumā: {rindas_sakuma}, kolonnas: {len(dati.columns)}")
jautajuma_zimes = (dati == "?").sum()
print("\n'?' skaits pa kolonnām:")
print(jautajuma_zimes[jautajuma_zimes > 0].to_string())
tuksas = dati.isna().sum()
print("\nJau tukšās vērtības ('NaN') pa kolonnām:")
print(tuksas[tuksas > 0].to_string())
print("\nAtbilžu (income) varianti:")
print(dati["income"].value_counts().to_string())

dati = dati.replace("?", pd.NA)

dati["income"] = dati["income"].str.rstrip(".")

dublikati = dati.duplicated().sum()
dati = dati.drop_duplicates()

ar_tuksumiem = dati.isna().any(axis=1).sum()
dati = dati.dropna()

dati = dati.drop(columns=["fnlwgt", "education"])

dati.to_csv(TIRAIS_FAILS, index=False)

rindas_beigas = len(dati)
print("\n=== Kopsavilkums ===")
print(f"Rindas sākumā:                      {rindas_sakuma}")
print(f"Izmestas, jo pilnīgi dublikāti:     {dublikati}")
print(f"Izmestas, jo trūkst vērtību:        {ar_tuksumiem}")
print(f"Rindas beigās:                      {rindas_beigas}")
print("Noņemtās kolonnas:                  fnlwgt, education")
print(f"Atbildes pēc labošanas:             {', '.join(dati['income'].unique())}")

if rindas_sakuma - dublikati - ar_tuksumiem == rindas_beigas:
    print("Pārbaude: sākums - izmestās = beigas, skaitļi sakrīt.")
else:
    print("KĻŪDA: rindu skaits nesakrīt!")

print(f"\nIztīrītie dati saglabāti failā {TIRAIS_FAILS}")
