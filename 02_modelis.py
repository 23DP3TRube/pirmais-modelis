# 02_modelis.py
# Nolasa tirs.csv, sadala datus treniņa un testa daļā un apmāca lēmumu koku, kas prognozē,
# vai cilvēka ienākumi ir virs 50 000 $ gadā. Precizitāti salīdzina ar bāzes līniju.

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# Nolasām iztīrītos datus, ko izveidoja 01_tirisana.py.
dati = pd.read_csv("tirs.csv")

# income ir tas, ko prognozējam (mērķis), bet pārējās 12 kolonnas ir pazīmes, pēc kurām modelis spriež.
y = dati["income"]
pazimes = dati.drop(columns=["income"])

# Lēmumu koks strādā tikai ar skaitļiem, tāpēc katru teksta kolonnu pārvēršam vairākās 0/1 kolonnās (piem. sex -> sex_Female un sex_Male).
X = pd.get_dummies(pazimes)

# 80 % rindu modelis izmanto mācībām, 20 % atliekam pārbaudei; random_state padara sadalījumu katru reizi vienādu, bet stratify saglabā vienādu ">50K" īpatsvaru abās daļās.
X_trenins, X_tests, y_trenins, y_tests = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Bāzes līnija: cik bieži būtu taisnība, ja vienmēr nosauktu treniņa datos biežāko atbildi.
biezaka_atbilde = y_trenins.value_counts().idxmax()
bazes_linija = (y_tests == biezaka_atbilde).mean()

# Lēmumu koks uzdod ne vairāk kā 4 jautājumus pēc kārtas, tāpēc tas ir pietiekami mazs, lai visu koku varētu izdrukāt un izsekot.
modelis = DecisionTreeClassifier(max_depth=4, random_state=42)
modelis.fit(X_trenins, y_trenins)

# Prognozējam testa rindām, kuras modelis mācoties nav redzējis, un salīdzinām ar patiesajām atbildēm.
prognozes = modelis.predict(X_tests)
precizitate = accuracy_score(y_tests, prognozes)

print("=== Precizitāte uz testa datiem ===")
print(f"Treniņa rindas: {len(X_trenins)}, testa rindas: {len(X_tests)}")
print(f"Modeļa precizitāte: {precizitate:.1%}   |   Bāzes līnija (vienmēr '{biezaka_atbilde}'): {bazes_linija:.1%}")
print(f"Starpība: {(precizitate - bazes_linija) * 100:+.1f} procentpunkti")
if precizitate > bazes_linija:
    print("Secinājums: modelis pārspēj bāzes līniju.")
else:
    print("Secinājums: modelis NEPĀRSPĒJ bāzes līniju, tātad tas nav labāks par biežākās atbildes minēšanu.")

# Kļūdu tabula parāda, kurās atbildēs modelis kļūdās: rindās ir patiesā atbilde, kolonnās modeļa prognoze.
print("\n=== Kļūdu tabula (testa dati) ===")
print(pd.crosstab(y_tests, prognozes, rownames=["patiesībā"], colnames=["prognoze"]))
atrasti = ((y_tests == ">50K") & (prognozes == ">50K")).sum() / (y_tests == ">50K").sum()
print(f"No cilvēkiem, kas patiesībā pelna >50K, modelis atpazīst {atrasti:.1%}.")

# Koks dod svarīgumu katrai 0/1 kolonnai atsevišķi (piem. sex_Male), tāpēc saskaitām tos atpakaļ pa oriģinālajām kolonnām.
svarigums_pa_0_1 = pd.Series(modelis.feature_importances_, index=X.columns)
svarigums = {}
for kolonna in pazimes.columns:
    piederigas = [k for k in X.columns if k == kolonna or k.startswith(kolonna + "_")]
    svarigums[kolonna] = svarigums_pa_0_1[piederigas].sum()
svarigums = pd.Series(svarigums).sort_values(ascending=False)

print("\n=== Kolonnu svarīgums (% no kopējā) ===")
print((svarigums * 100).round(1).to_string())
print(f"\nDivas svarīgākās kolonnas: {svarigums.index[0]} un {svarigums.index[1]}")

# Izdrukājam koka noteikumus, lai varētu izsekot, kā modelis nonāk pie katras prognozes.
print("\n=== Lēmumu koka noteikumi ===")
print(f"weights = cik treniņa cilvēku ar katru atbildi {list(modelis.classes_)} nonāca šajā lapā")
print(export_text(modelis, feature_names=list(X.columns), show_weights=True))

# Saliekam testa rindas kopā ar patieso atbildi un prognozi, lai atrastu rindas, kurās modelis kļūdījās.
testa_rindas = pazimes.loc[X_tests.index].copy()
testa_rindas["patiesi"] = y_tests
testa_rindas["prognoze"] = prognozes
kludainas = testa_rindas[testa_rindas["patiesi"] != testa_rindas["prognoze"]]

print(f"=== Kļūdainās prognozes: {len(kludainas)} no {len(testa_rindas)} testa rindām ===")
print("Pirmās trīs (virsrakstā rindas indekss; tirs.csv failā tā ir rinda indekss + 2):")
print(kludainas.head(3).T.to_string())
