# 3 laboratorinio darbo DBSCAN tyrimai

csv/ direktorijoje yra 2 failai:

1. B_no_outliers.csv yra orginali duomenų aibė, iš kurio pašalinta viena išskirtis.
2. 7_imtys.csv saugo į kiekvieną imtį įtrauktų eilučių indeksus.

requirements.txt pateikia naudotų paketų sąrašą bei jų versijas.

## failų paaiškinimai

### DBSCAN.py

Paleidus DBSCAN.py failą yra gaunama informacija 4-ajam skyriui:

- optimalios eps reikšmės, gautos su kiekvienu min_samples,
- 24 paleidimų, kurie sudarė daugiau nei vieną klasterį, t-SNE projekcijos,
- atskira geriausias vidinias metrikas turinčio paleidimo (min_samples = 8, eps = 2,176) t-SNE projekciją,
- geriausias vidines metrikas turinčio paleidimo klasių pasiskirstymą tarp klasterių ir pačių klasterių kompozicijas.

Taip pat sudaromi keli .csv failai, iš kurių svarbiausi:

- DBSCAN_experiments.csv, kuris saugo visų 35 paleidimų informaciją + kiekvieno paleidimo išorines metrikas, kurios yra lyginamos su min_samples = 8, eps = 2,176 paleidimu,
- DBSCAN_min_samples_8_eps8_experiments.csv, kuris saugo atliktų papildomų tyrimų su min_samples = 8 informaciją.

### 5_dbscan_pca.py

Paleidus 5_dbscan_pca.py failą yra gaunama informacija 5-ajam skyriui:

- PCA 2D ir 5D paleidimo projekcijos,
- lentelė, aprašanti PCA 2D paleidimo su geriausiomis vidinėmis metrikomis klasių pasiskirstymą klasteriuose bei klasterių kompozicijas,
- lentelė, aprašanti PCA 5D paleidimo su geriausiomis vidinėmis metrikomis klasių pasiskirstymą klasteriuose bei klasterių kompozicijas,.

Taip pat sudaromi keli .csv failai, iš kurių svarbiausi:

- 5_dbscan_pca_2d_experiments.csv, kuris saugo visų paleidimų, naudojančių PCA 2D erdvę informaciją + kiekvieno paleidimo išorines metrikas, kurios yra lyginamos su orginalios erdvės min_samples = 8, eps = 2,176 paleidimu,
- 5_dbscan_pca_5d_experiments.csv, kuris saugo visų paleidimų, naudojančių PCA 5D erdvę informaciją + kiekvieno paleidimo išorines metrikas, kurios yra lyginamos su orginalios erdvės min_samples = 8, eps = 2,176 paleidimu.

### 5_dbscan_tsne.py

Paleidus 5_dbscan_tsne.py failą gaunama informacija, indentiška 5_dbscan_pca.py, tačiau naudojant t-SNE 2D bei 5D.

### 5_dbscan_shared.py

Prieš paleidžiant šį failą, reikia buti paleidu 5_dbscan_pca.py bei 5_dbscan_tsne.py failus.

Paleidus 5_dbscan_shared.py failą, gaunama informacija 6-ajam skyriui:

- Atrinktų PCA ir t-SNE abiejų dimensijų paleidimų palyginimai su orginalia erdve,
- Atrinktų PCA ir t-SNE abiejų dimensijų paleidimų vidiniai ir išoriniai matai.

### 7_imciu_generavimas.py

Paleidus 7_imciu_generavimas.py failą yra sugeneruojama 10 imčių, kurių kiekvieną sudaro 80% pradinės duomenų aibės.

Taip pat yra sukuriamas 7_imtys.csv failas, kuris saugo į kiekvieną imtį įtrauktų eilučių indeksus.

### 7_dbscan_stabilumas.py

Paleidus 7_dbscan_stabilumas.py failą, gaunama informacija 7-ajam skyriui:

- boxplot'as, kuris vaizduoja visų 10 imčių tarpusavio lyginimų išorinių matų rezultatus,
- vidinių bei išorinių matų vidurkius ir standartinisu nuokrypius,
- kiekvienos imties sudarytų klasterizavimų informacija bei palyginimai su orginalios duomenų aibės klasterizavimu

Taip pat gaunami .csv failai, kurioje galima pamatyti visų imčių tarpusavio palyginimų informaciją.
