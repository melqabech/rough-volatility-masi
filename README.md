# Rough Volatility on the Moroccan Market : la volatilité du MASI est-elle rugueuse ?

Projet de recherche en finance quantitative. Il teste l'hypothèse de **volatilité rugueuse** de Gatheral, Jaisson et Rosenbaum (2018) sur l'indice **MASI** de la Bourse de Casablanca et la compare à d'autres marchés. Il corrige aussi les biais d'estimation propres aux données journalières par **inférence indirecte**.

## Question
Sur les grands marchés, la log-volatilité se comporte comme un mouvement brownien fractionnaire d'exposant de Hurst **H ≈ 0,1**, bien en dessous du H = 0,5 des modèles classiques (Heston, Hull-White). L'explication microstructurelle de ce phénomène (processus de Hawkes quasi instables, Jaisson et Rosenbaum 2016) suppose un marché très actif.

**Qu'en est-il sur un marché frontière peu liquide, sans trading haute fréquence, comme la Bourse de Casablanca ?** La question est très peu étudiée sur les marchés africains.

## Le problème méthodologique, et la réponse du projet
GJR estiment H sur la variance réalisée calculée à partir de rendements de 5 minutes. **Il n'existe pas de données intraday publiques pour le MASI.** On utilise donc un proxy journalier, l'estimateur de **Parkinson** fondé sur l'amplitude plus haut / plus bas, et on montre par simulation que :

| Source d'erreur | Effet sur H estimé |
|---|---|
| bruit de mesure du proxy journalier | **sous-estimation** (le variogramme est aplati par une constante 2η²) |
| agrégation de la volatilité sur la séance | **surestimation** quand H est petit |
| cotation discrète du plus haut / plus bas | biais de niveau |

L'estimateur principal est donc une **inférence indirecte**. On simule le modèle RFSV toutes les 5 minutes, on reconstruit les séances OHLC, puis on calcule exactement le même proxy que sur les données. Enfin, on choisit (H, ν) pour que le variogramme simulé reproduise le variogramme empirique. L'incertitude est mesurée par **bootstrap paramétrique**.

## Méthodologie
| Étape | Contenu | Code |
|---|---|---|
| 1. Données | lecture robuste des exports Investing.com, Bourse de Casablanca et Yahoo (FR/EN), contrôles qualité OHLC | `src/data_loading.py` |
| 2. Proxys | Parkinson, Garman-Klass, Rogers-Satchell, r² → log σ̂ | `src/volatility_proxies.py` |
| 3. Lois d'échelle | m(q,Δ) ∝ Δ^{ζ_q}, ζ_q = qH (GJR), test de monofractalité, sous-périodes | `src/roughness.py` |
| 4. Correction du bruit | variogramme γ(Δ) = cΔ^{2H} + 2η² par moindres carrés non linéaires | `src/roughness.py` |
| 5. Simulation RFSV | fBm exact (Davies-Harte), fOU, prix intraday, OHLC et variance intégrée | `src/simulation.py` |
| 6. Inférence indirecte | grille (H, ν) de 12 × 7 points, aléas communs, spécifications A et B (bruit de microstructure κ²), bootstrap paramétrique, test H < 0,5 | `src/inference.py` |
| 7. Prévision | prédicteur RFSV (un paramètre) contre HAR, AR(1) et marche aléatoire, test de Diebold-Mariano | `src/forecasting.py` |
| 8. Rapport | rapport LaTeX généré à partir de `results.json` | `src/report.py` |

## Résultats
| Marché | Période | H GJR naïf | **H II, spéc. A** (IC 95 %) | **H II, spéc. B** (IC 95 %) | κ² (B) |
|---|---|---|---|---|---|
| **MASI (Maroc)** | 2002-2022 (4 989 séances) | 0,058 | **0,020** [0,015 ; 0,025] | **0,063** [0,000 ; 0,165] | 0,047 |
| S&P 500 | 1999-2018 | 0,079 | **0,075** [0,035 ; 0,114] | **0,266** [0,189 ; 0,342] | 0,035 |
| Nasdaq Composite | 1999-2018 | 0,070 | **0,075** [0,035 ; 0,116] | **0,186** [0,071 ; 0,301] | 0,021 |
| VIX (vol. implicite, contrôle) | 2014-2018 | 0,282 | — | — | — |

Spécification A : seul le bruit du proxy reproduit par la simulation. Spécification B : on ajoute un bruit de microstructure i.i.d. de variance κ² (cours périmés, faible liquidité).

- **La volatilité du MASI est rugueuse.** H < 0,5 dans toutes les spécifications, avec une p-valeur conservatrice < 10⁻⁴. Son H est même **plus faible que celui du S&P 500** dans les deux spécifications (z = −2,7 en A, −3,1 en B), et le résultat tient sur la période commune 2002-2018.
- **Prudence d'interprétation** : le proxy du MASI est beaucoup plus bruité. L'autocorrélation des rendements vaut ρ₁ = 0,26 (contre −0,07 pour le S&P 500), signe de cours périmés dans l'indice. Une partie de la rugosité mesurée peut donc venir de la mesure elle-même.
- **Validation par simulation** : sur la vraie variance intégrée, GJR donne 0,17 pour un vrai H de 0,05. Sur le proxy de Parkinson, il sous-estime H d'environ un tiers. L'inférence indirecte retrouve le vrai H (notebook 03).
- **Limite d'identification** : avec un bruit libre (spéc. B), les données journalières ne fixent pas H précisément (0,075 contre 0,27 sur le S&P 500). Toutes les valeurs restent toutefois nettement sous 0,5.
- **Prévision** : sur le S&P 500 et le Nasdaq, le prédicteur RFSV, qui n'a qu'un paramètre, bat le HAR (Diebold-Mariano p = 0,0001 à 1 jour). **Sur le MASI, c'est le HAR qui gagne**, à tous les horizons : la rugosité mesurée ne s'y traduit pas par un gain de prévision.

Rapport complet : [`reports/rapport_volatilite_rugueuse.pdf`](reports/rapport_volatilite_rugueuse.pdf)

## Structure
```
rough_volatility_masi/
├── data/raw/                 # séries OHLC journalières (voir data/README.md)
├── data/processed/           # proxys de volatilité, table de simulation (générés)
├── notebooks/                # 01_donnees_et_proxys → 04_prevision (exécutés)
├── src/
│   ├── config.py             # chemins, marchés, grilles, graines
│   ├── data_loading.py       # lecture multi-format, nettoyage OHLC
│   ├── volatility_proxies.py # Parkinson, Garman-Klass, Rogers-Satchell, r²
│   ├── roughness.py          # GJR, ζ_q, variogramme corrigé du bruit, H glissant
│   ├── simulation.py         # fGn/fBm Davies-Harte, modèle RFSV intraday
│   ├── inference.py          # inférence indirecte (H, ν) et bootstrap paramétrique
│   ├── forecasting.py        # prédicteur RFSV, HAR, Diebold-Mariano
│   ├── plots.py              # style graphique
│   └── report.py             # génération et compilation du rapport LaTeX
├── reports/                  # rapport PDF + .tex, figures/, tables/, results.json
├── tests/                    # 21 tests unitaires (pytest)
└── run_pipeline.py           # exécute tout le projet
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py          # ≈ 3 min sur 4 cœurs (≈ 30 s de plus au premier lancement pour la table de simulation)
python -m src.report            # rapport PDF (nécessite pdflatex)
pytest -q                       # tests unitaires
```

## Limites
- Pas de données intraday : un proxy journalier est utilisé, et ses biais sont corrigés par simulation.
- L'export Investing.com est limité à 5 000 séances : l'échantillon du MASI s'arrête en janvier 2022. Pour l'étendre, déposer un second export (2022-2026) et le concaténer à `data/raw/masi.csv`.
- Le modèle RFSV simulé n'a ni effet de levier ni sauts.
- Pour le MASI, l'illiquidité (cours périmés dans l'indice) peut lisser la trajectoire. C'est une caractéristique du marché, pas une erreur de mesure, et le rapport en discute.

## Références principales
Gatheral, Jaisson et Rosenbaum (2018), *Volatility is rough*, Quantitative Finance · Fukasawa, Takabatake et Westphal (2022), Mathematical Finance · Bolko, Christensen, Pakkanen et Veliyev (2023), Journal of Econometrics · Gouriéroux, Monfort et Renault (1993), *Indirect inference* · Corsi (2009), HAR.
