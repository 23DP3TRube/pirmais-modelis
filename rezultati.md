# Rezultāti: pirmais modelis no nulles

Visi skaitļi šajā failā ir no `01_tirisana.py` un `02_modelis.py` izvades.

## 1. Kas ir šie dati un no kurienes tie nāk?

Datu kopa **Adult** (saukta arī „Census Income”) ir no UCI Machine Learning Repository. To 1996. gadā izveidoja Barry Becker un Ronny Kohavi no ASV Tautas skaitīšanas biroja 1994. gada datu bāzes. Licence ir CC BY 4.0, un saite un lejupielādes datums ir failā `dati/AVOTS.txt`.

Katra rinda ir viens cilvēks. Par katru cilvēku ir zināms:
- vecums un darba veids;
- izglītība (gadu skaits);
- ģimenes stāvoklis un loma ģimenē;
- profesija;
- rase un dzimums;
- kapitāla ienākumi un zaudējumi;
- nostrādātās stundas nedēļā;
- izcelsmes valsts.

Mērķa kolonna `income` rāda, vai cilvēka gada ienākumi ir virs 50 000 $ (`>50K`) vai ne (`<=50K`). Autori datos atstāja tikai cilvēkus, kas vecāki par 16 gadiem, strādā vismaz stundu nedēļā un kuriem ir kaut kādi ienākumi.

## 2. Kas ar datiem bija nepareizi un ko es ar tiem izdarīju?

UCI failu `data.csv` salika no diviem sākotnējiem failiem. Pirmās 32 561 rindas ir no `adult.data`, pēdējās 16 281 no `adult.test`. Abās daļās dati ir pierakstīti atšķirīgi:

| Problēma | Cik | Ko izdarīju |
|---|---|---|
| Pirmajā daļā trūkstošās vērtības ir `?` | workclass 1 836, occupation 1 843, native-country 583 | pārvērtu tās par tukšām vērtībām |
| Otrajā daļā trūkstošās vērtības ir `NaN` | workclass 963, occupation 966, native-country 274 | pandas tās jau nolasa kā tukšas |
| Otrajā daļā atbildēm galā ir punkts (`<=50K.`, `>50K.`) | 12 435 + 3 846 rindas | noņēmu punktu, un 4 atbilžu variantu vietā palika 2 |
| Pilnīgi dublikāti | 52 rindas | izmetu |
| Rindas, kurās trūkst kādas vērtības | 3 615 rindas | izmetu |
| `fnlwgt` ir aptaujas svars (cik iedzīvotāju rinda pārstāv), nevis cilvēka īpašība | 1 kolonna | noņēmu |
| `education` ir tas pats, kas `education-num`, tikai tekstā | 1 kolonna | noņēmu |

| Rindu skaits | Rindas |
|---|---|
| Sākumā | 48 842 |
| Izmestas, jo pilnīgi dublikāti | 52 |
| Izmestas, jo trūkst vērtību | 3 615 |
| **Beigās (`tirs.csv`)** | **45 175** |

**Kāpēc tieši šāda secība:**
- **Dublikātus meklēju tikai pēc tam, kad `?` un punkti bija salaboti.** Ja meklētu uzreiz, atrastu tikai 29 dublikātus. Vienādas rindas abās faila daļās izskatījās atšķirīgas: `?` pret `NaN` un `<=50K` pret `<=50K.`.
- **Dublikātus meklēju, kamēr `fnlwgt` vēl ir datos.** Ar `fnlwgt` pilnīgi vienāda rinda ir ieraksta kopija. Ja `fnlwgt` noņemtu vispirms, par dublikātiem uzskatītu 6 374 rindas, tātad tūkstošiem dažādu cilvēku, kuriem vienkārši sakrīt vecums, izglītība, profesija un citas pazīmes.
- **Kāpēc kopijas jāizmet.** Kopija varētu nonākt gan treniņa, gan testa datos. Tad modeli pārbaudītu ar piemēru, ko tas jau ir redzējis.
- **Rindas ar trūkstošām vērtībām izmetu, nevis aizpildīju.** Tās ir tikai 7,4 % rindu. Ja tās aizpildītu, man būtu jāizdomā cilvēka profesija vai valsts.

## 3. Ko modelis prognozē un cik labi?

Modelis ir lēmumu koks ar ne vairāk kā 4 jautājumu līmeņiem. Tas prognozē, vai cilvēka ienākumi ir virs 50 000 $. Datus sadalīju tā: 36 140 rindas mācībām un 9 035 rindas pārbaudei. Pārbaudes rindas modelis mācoties neredzēja.

| | Precizitāte | Kļūdas (no 9 035) |
|---|---|---|
| Bāzes līnija (vienmēr saka `<=50K`) | 75,2 % | 2 240 |
| Lēmumu koks | **84,1 %** | **1 441** |

**Modelis pārspēj bāzes līniju par 8,8 procentpunktiem, un starpība ir vērā ņemama:**
- modelis kļūdās par 799 reizēm mazāk nekā bāzes līnija, tātad novērš 36 % no tās kļūdām;
- šie 8,8 procentpunkti ir ~800 cilvēku. Ja testa datos būtu tikai 50 rindas, tādu starpību varētu radīt nejaušība (tās būtu ~4 rindas), bet ne pie 9 035 rindām.

**Tomēr precizitāte 84 % izklausās labāk, nekā ir patiesībā.** 75 % var iegūt, neko nedarot, jo trīs ceturtdaļas cilvēku pelna `<=50K`. Kļūdu tabula parāda modeļa vājo vietu:

| patiesībā \ prognoze | `<=50K` | `>50K` |
|---|---|---|
| `<=50K` | 6 423 | 372 |
| `>50K` | 1 069 | 1 171 |

No cilvēkiem, kas patiesībā pelna `>50K`, modelis atpazīst tikai **52,3 %** (1 171 no 2 240). Tātad modelis labi pasaka „šis cilvēks visticamāk pelna mazāk”. Bet tieši tos, kas pelna vairāk, tas atrod tikai katru otro reizi.

## 4. Kuras divas kolonnas izrādījās svarīgākās un vai tas ir loģiski?

1. **`marital-status`: 49,6 %** no kopējā svarīguma. Pašā pirmajā jautājumā koks jautā, vai cilvēks ir precējies un dzīvo kopā ar laulāto (`Married-civ-spouse`).
2. **`capital-gain`: 22,5 %.** Tie ir ienākumi no ieguldījumiem, piemēram, no akciju vai īpašuma pārdošanas.

Trešā vieta ir tuvu: `education-num` ar 21,8 %.

**`capital-gain` ir loģiska.** Kapitāla ienākumi vispār ir tikai 8,4 % cilvēku, jo tiem vajag uzkrājumus vai īpašumu. No cilvēkiem, kuru `capital-gain` ir lielāks par 7 055 $, `>50K` pelna 98,7 %.

**`marital-status` pirmajā brīdī nešķiet loģiska,** jo laulība pati par sevi algu nepalielina. Bet koks meklē nevis cēloni, bet pazīmi, kas visvairāk sakrīt ar atbildi. Šajos datos precētie no pārējiem atšķiras šādi:

| | Precētie | Pārējie |
|---|---|---|
| Pelna `>50K` | 45,4 % | 6,8 % |
| Vidējais vecums | 42,9 gadi | 34,8 gadi |
| Vīrieši | 89,5 % | 48,3 % |

Tātad ģimenes stāvoklis darbojas kā aizstājējs vecumam, darba pieredzei un dzimumam. 1994. gada ASV ģimenes galvenais pelnītājs biežāk bija precēts vīrietis.

**Kāpēc citām kolonnām svarīgums ir 0 %.** Kolonnai `relationship` svarīgums ir 0 %, bet ne tāpēc, ka tā nebūtu svarīga. Tā satur gandrīz to pašu informāciju, ko `marital-status` (`Husband`/`Wife` nozīmē precējies). Koks izmantoja vienu no tām, un otrai vairs nebija ko piebilst. Arī `age`, `hours-per-week` un `occupation` svarīgums ir gandrīz 0 %. Tas nenozīmē, ka tās ienākumus neietekmē: kokam ir tikai 4 jautājumu līmeņi, un tos visus jau aizņēma citas kolonnas.

## 5. Viena konkrēta rinda, kurā modelis kļūdās

Šī ir `tirs.csv` 882. rinda (indekss 880):

| age | workclass | education-num | marital-status | occupation | relationship | race | sex | capital-gain | capital-loss | hours-per-week | native-country |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 44 | Self-emp-inc | 10 | Married-civ-spouse | Sales | Husband | White | Male | 0 | 0 | 70 | United-States |

Patiesībā šis cilvēks pelna **`>50K`**, bet modelis prognozēja **`<=50K`**.

**Ceļš pa koku:**
1. `marital-status` ir `Married-civ-spouse`, tāpēc koks iet pa labi.
2. `education-num` = 10 ≤ 12,5, tāpēc pa kreisi.
3. `capital-gain` = 0 ≤ 5 095,5, tāpēc pa kreisi.
4. `capital-loss` = 0 ≤ 1 782,5, tāpēc pa kreisi.
5. Rinda nonāk lapā, kurā no treniņa datiem bija 7 690 cilvēki ar `<=50K` un 3 080 ar `>50K`. Tāpēc modelis saka `<=50K` (71 % pret 29 %).

**Kāpēc tieši šeit modelis kļūdījās:**
- **Cilvēks ir lapas mazākumā.** Arī treniņa datos 29 % šādu cilvēku pelna `>50K`, bet katra koka lapa var dot tikai vienu atbildi.
- **Divas svarīgas pazīmes modelis vispār neņēma vērā.** Šis cilvēks strādā **70 stundas nedēļā** un ir **`Self-emp-inc`** (pašnodarbināts ar savu uzņēmumu). Abas liecina par lieliem ienākumiem, bet koks savus 4 jautājumus jau iztērēja ģimenes stāvoklim, izglītībai un kapitālam. Testa datos šajā pašā lapā ir 105 `Self-emp-inc` cilvēki, un 54 no viņiem (51 %) pelna `>50K`. Ja koks drīkstētu pajautāt arī par darba veidu, daļu šādu kļūdu tas izlabotu.
- **Šī lapa ir modeļa lielākā vājā vieta.** Testa datos tajā nonāk 2 750 cilvēki, un 822 no viņiem patiesībā pelna `>50K`. Tie ir 822 no visām 1 441 modeļa kļūdām.

## 6. Ko ar šo modeli NEDRĪKST darīt?

**Šo modeli nedrīkst izmantot bankā Latvijā, lai izlemtu, vai konkrētam cilvēkam izsniegt kredītu** (pēc tā, vai viņa ienākumi ir pietiekami lieli). Iemesli:

1. **Dati ir par citu valsti un citu laiku.** Tie ir par ASV 1994. gadā, vairāk nekā pirms 30 gadiem. 50 000 $ toreiz pēc inflācijas šodien atbilst aptuveni divreiz lielākai summai. Latvijas algas, profesijas un nodokļi ir pavisam citādi, un datos nav neviena Latvijas iedzīvotāja.
2. **Galvenais kritērijs ir ģimenes stāvoklis.** Cilvēkus, kas nav precējušies vai nedzīvo kopā ar laulāto, modelis gandrīz vienmēr ieliek `<=50K` grupā. Treniņa datos tas tā notiek 98 % gadījumu, jo no viņiem `>50K` pelna tikai 6,8 %. Tā būtu diskriminācija pēc ģimenes stāvokļa un netieši arī pēc dzimuma un vecuma. Kredīta lēmums būtu atkarīgs no tā, vai cilvēks ir precējies, nevis no viņa paša ienākumiem.
3. **Modelis neatpazīst pusi no tiem, kas pelna vairāk.** Tas atpazīst tikai 52 % cilvēku, kuri patiesībā pelna `>50K`. Gandrīz pusei maksātspējīgu cilvēku kredīts tiktu atteikts nepamatoti.

Turklāt ES Mākslīgā intelekta akts cilvēku kredītspējas vērtēšanu uzskata par augsta riska MI lietojumu, kam vajadzīgas stingras pārbaudes. Šis mācību modelis tām neatbilst.

## Pašvērtējums

1. **Izdevās** atklāt, ka datu kopa ir salikta no diviem failiem ar atšķirīgu pierakstu (`?` un `NaN`, atbildes ar punktu un bez), to visu salabot un skriptā parādīt, cik rindu un kāpēc tika izmestas.
2. **Neizdevās** uztaisīt modeli, kas labi atrod cilvēkus ar lieliem ienākumiem: tas atpazīst tikai 52 % no viņiem, un mazais 4 līmeņu koks vispār neizmanto vecumu, nostrādātās stundas un profesiju.
3. **Nākamreiz** es salīdzinātu vairākus koka dziļumus vai citu modeli un vērtētu ne tikai precizitāti, bet arī to, cik cilvēku ar `>50K` modelis atrod, jo precizitāte vien rāda modeli labāku, nekā tas ir.
