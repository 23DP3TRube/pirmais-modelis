# Pirmais modelis no nulles: ienākumu prognoze (UCI Adult)

Patstāvīgais darbs mākslīgajā intelektā. Projekts parāda pilnu ķēdi no neapstrādātiem datiem līdz modelim un secinājumiem. Datu kopa ir UCI Adult: ASV 1994. gada iedzīvotāju dati. Modelis prognozē, vai cilvēka gada ienākumi ir virs 50 000 $.

## Ko projekts dara

1. **`01_tirisana.py`** nolasa neapstrādāto datu kopu `dati/data.csv` (48 842 rindas) un salabo tajā atrastās problēmas:
   - trūkstošās vērtības, kas pierakstītas divos dažādos veidos;
   - atbildes ar lieku punktu;
   - dublikātus;
   - nevajadzīgas kolonnas.

   Iztīrītos datus skripts saglabā failā `tirs.csv` (45 175 rindas). Tas izvada, cik rindu bija sākumā, cik palika beigās un cik tika izmestas katra iemesla dēļ. Oriģinālo failu skripts nemaina.
2. **`02_modelis.py`** nolasa `tirs.csv` un sadala datus treniņa (80 %) un testa (20 %) daļā. Tad tas apmāca lēmumu koku (`DecisionTreeClassifier`) un izvada:
   - modeļa precizitāti blakus bāzes līnijai;
   - kļūdu tabulu;
   - divas svarīgākās kolonnas;
   - koka noteikumus;
   - rindas, kurās modelis kļūdās.
3. **`rezultati.md`** skaidro rezultātus: kas ir dati, kas ar tiem bija nepareizi, cik labs ir modelis un ko ar to nedrīkst darīt.

## Struktūra

```
dati/
    data.csv          neapstrādātā datu kopa, tieši tāda, kāda lejupielādēta
    AVOTS.txt         saite, lejupielādes datums un licence
01_tirisana.py        datu tīrīšana -> tirs.csv
02_modelis.py         modelis, bāzes līnija, svarīgākās kolonnas
tirs.csv              iztīrītie dati
rezultati.md          rezultātu interpretācija un pašvērtējums
README.md             šis fails
```

## Vajadzīgās bibliotēkas

| Rīks | Pārbaudītā versija |
|---|---|
| Python | 3.11.9 |
| pandas | 3.0.6 |
| scikit-learn | 1.9.1 |

Instalēšana:

```
python -m pip install pandas scikit-learn
```

## Palaišana

Komandas jāizpilda projekta mapē (tajā, kur ir šis README), jo skripti failus meklē pēc relatīvā ceļa:

```
python 01_tirisana.py
python 02_modelis.py
```

Pirmais skripts izveido `tirs.csv`, ko izmanto otrais, tāpēc tie jāpalaiž šādā secībā. Rezultāts katru reizi ir vienāds, jo datu sadalījumam un modelim ir fiksēts `random_state=42`.

## Rezultāts īsumā

| | Precizitāte uz testa datiem |
|---|---|
| Bāzes līnija (vienmēr `<=50K`) | 75,2 % |
| Lēmumu koks (`max_depth=4`) | 84,1 % |

Divas svarīgākās kolonnas ir `marital-status` un `capital-gain`. Sīkāk par to [rezultati.md](rezultati.md).(rezultatus apkopoju ar MI palidzibu, ofc neskaitot pasvertejumu)
