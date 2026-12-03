# 3 laboratorinio darbo DBSCAN tyrimai

csv/ direktorija skirta tik skaitymui. Joje, be kitų skriptų skaitomų tarpinių failų (žr. README.md), yra:

1. B.csv yra orginali duomenų aibė.
2. B_no_outlier.csv yra orginali duomenų aibė, iš kurios pašalinta viena išskirtis.
3. 7_imtys.csv saugo į kiekvieną imtį įtrauktų eilučių indeksus.

Visi skriptai yra funkcijos/ direktorijoje (arba kaip funkcijos main.py faile), o jų sukurti .csv failai saugomi rezultatai/ direktorijoje.

requirements.txt pateikia naudotų paketų sąrašą bei jų versijas.

## failų paaiškinimai

### DBSCAN.py

Paleidus DBSCAN.py failą yra gaunama informacija 4-ajam skyriui:

- optimalios eps reikšmės, gautos su kiekvienu min_samples,
- 24 paleidimų, kurie sudarė daugiau nei vieną klasterį, t-SNE projekcijos,
- atskira geriausias vidinias metrikas turinčio paleidimo (min_samples = 8, eps = 2,176) t-SNE projekciją,
- geriausias vidines metrikas turinčio paleidimo klasių pasiskirstymą tarp klasterių ir pačių klasterių kompozicijas.

Taip pat rezultatai/ direktorijoje sudaromi keli .csv failai, iš kurių svarbiausi:

- DBSCAN_experiments.csv, kuris saugo visų 35 paleidimų informaciją + kiekvieno paleidimo išorines metrikas, kurios yra lyginamos su min_samples = 8, eps = 2,176 paleidimu,
- DBSCAN_min_samples_8_eps8_experiments.csv, kuris saugo atliktų papildomų tyrimų su min_samples = 8 informaciją.

### 5_dbscan_pca.py

Paleidus 5_dbscan_pca.py failą yra gaunama informacija 5-ajam skyriui. Kiekvienoje erdvėje naudojamas min_samples = 8, o eps parenkamas automatiškai pagal k-atstumų grafiko „kelią“ (knee):

- PCA 2D ir 5D klasterizavimų projekcijos (img/5_dbscan_pca_clusters_comparison.png),
- lentelė, aprašanti PCA 2D klasterizavimo klasių pasiskirstymą klasteriuose bei klasterių kompozicijas,
- lentelė, aprašanti PCA 5D klasterizavimo klasių pasiskirstymą klasteriuose bei klasterių kompozicijas.

Taip pat rezultatai/ direktorijoje išsaugomos PCA koordinatės (5_pca_2d.csv, 5_pca_5d.csv) ir PCA svoriai (5_pca_loadings.csv).

### 5_dbscan_tsne.py

Paleidus 5_dbscan_tsne.py failą gaunama informacija, identiška 5_dbscan_pca.py, tačiau naudojant t-SNE 2D bei 5D (img/5_dbscan_tsne_clusters_comparison.png).

### 5_dbscan_shared.py

Šis failas skaito PCA ir t-SNE koordinates iš csv/ direktorijos (5_pca_2d.csv, 5_pca_5d.csv, 5_tsne_2d.csv, 5_tsne_5d.csv; jie ten jau įkelti) ir kiekvienoje erdvėje iš naujo klasterizuoja su min_samples = 8 ir „kelio“ eps.

Paleidus 5_dbscan_shared.py failą, gaunama informacija 6-ajam skyriui:

- PCA ir t-SNE abiejų dimensijų klasterizavimų palyginimai su originalia erdve (min_samples = 8, eps = 2,176),
- išoriniai matai (ARI, NMI, Jaccard), klasterių ir triukšmo taškų skaičiai; suvestinė išsaugoma rezultatai/5_dbscan_agreement.csv.

### 7_imciu_generavimas.py

Paleidus 7_imciu_generavimas.py failą yra sugeneruojama 10 imčių, kurių kiekvieną sudaro 80% pradinės duomenų aibės.

Taip pat yra sukuriamas rezultatai/7_imtys.csv failas (csv/7_imtys.csv neperrašomas), kuris saugo į kiekvieną imtį įtrauktų eilučių indeksus.

### 7_dbscan_stabilumas.py

Paleidus 7_dbscan_stabilumas.py failą, gaunama informacija 7-ajam skyriui:

- boxplot'as, kuris vaizduoja visų 10 imčių tarpusavio lyginimų išorinių matų rezultatus,
- vidinių bei išorinių matų vidurkius ir standartinisu nuokrypius,
- kiekvienos imties sudarytų klasterizavimų informacija bei palyginimai su orginalios duomenų aibės klasterizavimu

Taip pat rezultatai/ direktorijoje gaunami .csv failai, kurioje galima pamatyti visų imčių tarpusavio palyginimų informaciją.
