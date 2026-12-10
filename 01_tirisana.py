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

# Failā trūkstošās vērtības ir gan "?", gan "NaN", tāpēc arī "?" pārvēršam par tukšu vērtību.
dati = dati.replace("?", pd.NA)

# Otrās faila daļas atbildēm galā ir punkts ("<=50K."), tāpēc to noņemam.
dati["income"] = dati["income"].str.rstrip(".")

# Izmetam pilnīgi vienādas rindas, kamēr fnlwgt vēl ir datos, lai kopija nenonāktu gan treniņā, gan testā.
dublikati = dati.duplicated().sum()
dati = dati.drop_duplicates()

# Izmetam rindas ar tukšām vērtībām, jo to ir tikai ~7 % un, aizpildot tās, mēs izdomātu datus.
ar_tuksumiem = dati.isna().any(axis=1).sum()
dati = dati.dropna()

# Noņemam fnlwgt, jo tas ir aptaujas svars, nevis cilvēka īpašība, un education, jo tā atkārto education-num.
dati = dati.drop(columns=["fnlwgt", "education"])

# Saglabājam jaunā failā, lai oriģinālais dati/data.csv paliktu neskarts.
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
