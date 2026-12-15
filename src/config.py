"""Chemins, marchés étudiés et hyper-paramètres du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"
for _d in (DATA_RAW, DATA_PROCESSED, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 2027

# Marchés : nom court -> (fichier brut, libellé, groupe).
# Les fichiers absents sont ignorés par le pipeline : il suffit de déposer un CSV
# (export Investing.com, Bourse de Casablanca ou Yahoo) dans data/raw/ pour l'ajouter.
MARKETS = {
    "MASI":   ("masi.csv",   "MASI (Maroc)",              "Afrique"),
    "EGX30":  ("egx30.csv",  "EGX 30 (Égypte)",           "Afrique"),
    "JSE40":  ("jse40.csv",  "FTSE/JSE Top 40 (Afr. du Sud)", "Afrique"),
    "NGXASI": ("ngxasi.csv", "NGX ASI (Nigeria)",         "Afrique"),
    "TUNINDEX": ("tunindex.csv", "TUNINDEX (Tunisie)",    "Afrique"),
    "BVSP":   ("bvsp.csv",   "Bovespa (Brésil)",          "Émergent"),
    "NIFTY":  ("nifty.csv",  "Nifty 50 (Inde)",           "Émergent"),
    "SP500":  ("sp500.csv",  "S&P 500 (États-Unis)",      "Développé"),
    "NASDAQ": ("nasdaq.csv", "Nasdaq Composite (États-Unis)", "Développé"),
}
BENCHMARK = "SP500"

# Estimation de la rugosité
LAGS = list(range(1, 51))         # Δ en jours de bourse (régressions log-log)
LAGS_SHORT = list(range(1, 21))   # pour l'estimateur corrigé du bruit
II_LAGS = list(range(1, 31))      # moments appariés par l'inférence indirecte
II_BOOT = 40                      # répétitions du bootstrap paramétrique
QS = [0.5, 1.0, 1.5, 2.0, 3.0]    # moments q de Gatheral-Jaisson-Rosenbaum
MIN_OBS = 750                     # ≈ 3 ans de données minimum par marché
ROLL_WINDOW = 750                 # fenêtre glissante (≈ 3 ans)
ROLL_STEP = 21

# Simulation RFSV (validation et inférence indirecte)
INTRADAY_STEPS = 78               # pas de 5 minutes sur une séance de 6h30
SIM_DAYS = 2500
II_H_GRID = [0.01, 0.03, 0.05, 0.08, 0.11, 0.14, 0.18, 0.24, 0.32, 0.42, 0.55, 0.70]
II_NU_GRID = [0.15, 0.25, 0.35, 0.50, 0.70, 1.00, 1.40]
II_REPS = 3

# Prévision
FORECAST_HORIZONS = [1, 5, 20]
TEST_FRACTION = 0.3

# Couleurs catégorielles fixes par marché (palette validée daltonisme, ordre fixe)
COLORS = {
    "SP500": "#257de0", "MASI": "#f47230", "NASDAQ": "#00b894", "EGX30": "#f2a600",
    "JSE40": "#ee7fac", "NGXASI": "#008a17", "BVSP": "#6a4ce2", "NIFTY": "#ec4647",
    "TUNINDEX": "#8c8c8c", "VIX": "#666666",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
