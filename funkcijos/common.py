from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "csv"
IMG_DIR = ROOT / "img"
REZ_DIR = ROOT / "rezultatai"  # visi sugeneruoti .csv rezultatai
IMG_DIR.mkdir(exist_ok=True)
REZ_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
CLASS_COL = "class"

N_SAMPLES = 10
SAMPLE_FRAC = 0.8
SAMPLES_FILE = CSV_DIR / "7_imtys.csv"  # skaitoma (csv/ tik skaitymui)
NEW_SAMPLES_FILE = REZ_DIR / "7_imtys.csv"  # 7_imciu_generavimas iraso cia

def load_B():
    # Grazinam:
    # X - pozymiu matrica klasterizavimui,
    # Y - klases interpretacijai

    df = pd.read_csv(CSV_DIR / "B_no_outlier.csv")
    y = df[CLASS_COL]
    X = df.drop(columns=CLASS_COL)
    return X, y

def load_B_sample(i):
    X, y = load_B()
    samples = pd.read_csv(SAMPLES_FILE)
    idx = samples.loc[samples["imtis"] == i, "indeksas"].to_numpy()
    return X.loc[idx], y.loc[idx]