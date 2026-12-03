## Prieš paleidžiant

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## `main.py` paleidimas

`main.py` galimi trys paleidimo būdai:

```bash
python main.py all        # vientisas kodas
python main.py <skyrius>  # visi tam tikro ataskaitos  skyriaus skriptai, pvz. python main.py 4
python main.py <skriptas> # paleidžia vieną skriptą, pvz. python main.py 3_elbow (žr. /funkcijos folderį)
```

- Be argumentų (`python main.py`) parodomas skyrių ir skriptų sąrašas. 
- Argumentus galima derinti, pvz. `python main.py 3 5_kmeans_pca`.

Atskirus skriptus galima paleisti ir po vieną iš `funkcijos/` aplanko, pvz. `python funkcijos/3_elbow.py`.

## Struktūra

| Direktorija | Paskirtis |
| --- | --- |
| `csv/` | Netrinti, reikalingi skaitymui. Pradiniai duomenys (`B.csv`, `B_no_outlier.csv`, `7_imtys.csv`) ir visi `.csv` failai, kuriuos skaito kiti skriptai (žr. „Priklausomybės“). Skriptai čia nieko nerašo. |
| `rezultatai/` | Visi skriptų sugeneruoti `.csv` failai. |
| `img/` | Sukurtos vizualizacijos, grafikai. |
| `funkcijos/` | Atskiri kiekvieno skyriaus skriptai |
| `main.py` | Visi skriptai viename faile. |


## Priklausomybės

Skriptai, kuriems reikia ankstesnių skriptų rezultatų, juos skaito iš `csv/` aplanko. Ten jau yra visi reikalingi failai, todėl bet kurį skriptą galima paleisti atskirai, nepaleidus ankstesnių.

Atskirus skriptus vis dar galima paleisti ir po vieną iš `funkcijos/` aplanko, pvz. `python funkcijos/3_elbow.py`.