Prieš paleidžiant:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## `merged.py` paleidimas

`merged.py` faile kiekvienas skriptas yra atskira funkcija (`run_<failo pavadinimas>`), o virš kiekvienos funkcijos komentaru nurodytas orginalus failas. Norimi skriptai paleidžiami nurodant jų pavadinimus (su `.py` arba be):

```bash
python merged.py                              # parodo galimų pavadinimų sąrašą
python merged.py 3_elbow                      # paleidžia vieną skriptą
python merged.py 4_kmeans_full 4_projekcijos  # paleidžia kelis, nurodyta tvarka
python merged.py all                          # paleidžia visus, priklausomybių tvarka
```

Rezultatai, kaip ir su atskirais skriptais, išsaugomi `csv/` ir `img/` direktorijose.

### Priklausomybės

Kai kurie skriptai skaito .csv failus, kuriuos sukuria ankstesni skriptai, todėl juos reikia paleisti šia tvarka (`all` tai daro automatiškai):

| Skriptas | Prieš jį reikia paleisti |
| --- | --- |
| `4_kmeans_random_coords` | `4_kmeans_full` |
| `4_projekcijos` | `4_kmeans_full`, `4_kmeans_random_coords` |
| `5_kmeans_shared` | `5_kmeans_pca`, `5_kmeans_tsne` |
| `5_dbscan_shared` | `DBSCAN`, `5_dbscan_pca`, `5_dbscan_tsne` |
| `6_kmeans_matai` | `4_kmeans_random_coords`, `5_kmeans_pca`, `5_kmeans_tsne` |

`7_kmeans_stabilumas` ir `7_dbscan_stabilumas` naudoja repozitorijoje esantį `csv/7_imtys.csv` failą; `7_imciu_generavimas` jį sugeneruoja iš naujo.

Pirmasis t-SNE 5D skaičiavimas (`5_kmeans_tsne` arba `5_dbscan_tsne`) naudoja `method="exact"` ir gali užtrukti kelias minutes. Rezultatas išsaugomas `csv/5_tsne_5d.csv` faile, todėl vėlesni paleidimai yra greiti.

Atskirus skriptus vis dar galima paleisti ir po vieną, pvz. `python 3_elbow.py`. Ką sukuria DBSCAN skriptai, aprašyta `README-DBSCAN.md` faile.
