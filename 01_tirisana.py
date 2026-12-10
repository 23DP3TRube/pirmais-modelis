# 01_tirisana.py
# Nolasa neapstrādāto UCI Adult datu kopu (dati/data.csv), iztīra to un saglabā tirs.csv.
# Oriģinālo failu skripts tikai nolasa un nekad tajā neraksta.

import pandas as pd

ORIGINALAIS_FAILS = "dati/data.csv"
TIRAIS_FAILS = "tirs.csv"

# Nolasām CSV failu; pandas teksta vērtību "NaN" (faila otrajā daļā) automātiski pārvērš par tukšu vērtību, bet "?" (pirmajā daļā) atstāj kā parastu tekstu.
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

# 1. solis: UCI šo failu salika no diviem failiem, kuros trūkstošās vērtības pierakstītas atšķirīgi ("?" un "NaN"), tāpēc arī "?" pārvēršam par tukšu vērtību, lai abas daļas būtu vienādas.
dati = dati.replace("?", pd.NA)

# 2. solis: faila otrās daļas atbildēm galā ir punkts ("<=50K." un ">50K."), tāpēc to noņemam, citādi modelis redzētu četras dažādas atbildes divu vietā.
dati["income"] = dati["income"].str.rstrip(".")

# 3. solis: izmetam pilnīgi vienādas rindas tikai tagad, kad abu daļu pieraksts ir vienādots un fnlwgt vēl ir datos, jo tad vienāda rinda ir tā paša ieraksta kopija, kas varētu nonākt gan treniņa, gan testa datos.
dublikati = dati.duplicated().sum()
dati = dati.drop_duplicates()

# 4. solis: izmetam rindas, kurās trūkst darba veida, profesijas vai izcelsmes valsts, jo to ir mazāk par 10 % un, aizpildot tās, mēs izdomātu datus par reāliem cilvēkiem.
ar_tuksumiem = dati.isna().any(axis=1).sum()
dati = dati.dropna()

# 5. solis: noņemam kolonnu fnlwgt, jo tas ir aptaujas svars (cik iedzīvotājus šī rinda pārstāv), nevis cilvēka īpašība, un education, jo tā ir tā pati informācija, kas education-num, tikai teksta veidā.
dati = dati.drop(columns=["fnlwgt", "education"])

# 6. solis: saglabājam rezultātu jaunā failā, lai oriģinālais dati/data.csv paliktu neskarts.
dati.to_csv(TIRAIS_FAILS, index=False)

rindas_beigas = len(dati)
print("\n=== Kopsavilkums ===")
print(f"Rindas sākumā:                      {rindas_sakuma}")
print(f"Izmestas, jo pilnīgi dublikāti:     {dublikati}")
print(f"Izmestas, jo trūkst vērtību:        {ar_tuksumiem}")
print(f"Rindas beigās:                      {rindas_beigas}")
print("Noņemtās kolonnas:                  fnlwgt, education")
print(f"Atbildes pēc labošanas:             {', '.join(dati['income'].unique())}")

# Pārbaudām, ka katra izmestā rinda ir uzskaitīta tieši vienu reizi.
if rindas_sakuma - dublikati - ar_tuksumiem == rindas_beigas:
    print("Pārbaude: sākums - izmestās = beigas, skaitļi sakrīt.")
else:
    print("KĻŪDA: rindu skaits nesakrīt!")

print(f"\nIztīrītie dati saglabāti failā {TIRAIS_FAILS}")
