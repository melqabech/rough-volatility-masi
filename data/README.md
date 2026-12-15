# Données

## `raw/` : fichiers bruts (un fichier par indice, CSV ou Excel)

| Fichier | Indice | Source |
|---|---|---|
| `sp500.csv`, `nasdaq.csv` | S&P 500, Nasdaq Composite (1999-2018, OHLC) | exports Yahoo Finance distribués avec le paquet `arch`, écrits automatiquement par `run_pipeline.py` |
| `vix.csv` | VIX (2014-2018) | idem |
| `masi.csv` | MASI, Bourse de Casablanca | export **Investing.com** (« MASI Données historiques », vue Quotidien) ou **casablanca-bourse.com** (historique de l'indice) |
| `egx30.csv`, `jse40.csv`, `ngxasi.csv`, `tunindex.csv`, `bvsp.csv`, `nifty.csv` | autres marchés émergents (facultatif) | exports Investing.com |

Pour ajouter un marché, il suffit de déposer le fichier sous le nom indiqué (`.csv`, `.xlsx` ou `.xls`), puis de relancer `python run_pipeline.py`. Le lecteur (`src/data_loading.py`) reconnaît automatiquement :
- les en-têtes en français (`Date, Dernier, Ouv., Plus Haut, Plus Bas`) ou en anglais (`Date, Price, Open, High, Low`), et le format Yahoo ;
- les nombres `12,345.67`, `12.345,67` et `12 345,67` ;
- les dates jour/mois ou mois/jour, en ordre croissant ou décroissant.

Les colonnes **Plus haut** et **Plus bas** sont importantes : sans elles, le pipeline se rabat sur le rendement au carré, un proxy beaucoup plus bruité.

## `processed/` (généré)
- `<marché>_proxies.csv` : proxys de variance journaliers (Parkinson, Garman-Klass, Rogers-Satchell, r²) et log-volatilité retenue ;
- `ii_table.npz` : variogrammes simulés du modèle RFSV sur la grille (H, ν), mis en cache pour l'inférence indirecte.
