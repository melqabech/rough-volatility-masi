"""Proxys journaliers de la variance intra-journalière.

Faute de données intraday (5 minutes) accessibles pour la Bourse de Casablanca,
la variance intégrée d'une séance  IV_t = ∫_t σ_s² ds  est approchée par des
estimateurs fondés sur l'amplitude (range) de la séance. Pour un mouvement
brownien de volatilité constante σ sur la séance, ils sont sans biais pour σ² :

    Parkinson (1980)        : (ln H/L)² / (4 ln 2)
    Garman-Klass (1980)     : ½ (ln H/L)² − (2 ln 2 − 1)(ln C/O)²
    Rogers-Satchell (1991)  : ln(H/C) ln(H/O) + ln(L/C) ln(L/O)

Leur variance relative est 5 à 7 fois plus faible que celle du rendement
au carré r_t², proxy de dernier recours lorsque seuls les cours de clôture
sont disponibles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)


def parkinson(df: pd.DataFrame) -> pd.Series:
    return np.log(df["high"] / df["low"]) ** 2 / (4 * LN2)


def garman_klass(df: pd.DataFrame) -> pd.Series:
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return 0.5 * hl ** 2 - (2 * LN2 - 1) * co ** 2


def rogers_satchell(df: pd.DataFrame) -> pd.Series:
    h, l, o, c = (np.log(df[k]) for k in ("high", "low", "open", "close"))
    return (h - c) * (h - o) + (l - c) * (l - o)


def squared_return(df: pd.DataFrame) -> pd.Series:
    return np.log(df["close"]).diff() ** 2


PROXIES = {
    "parkinson": parkinson,
    "garman_klass": garman_klass,
    "rogers_satchell": rogers_satchell,
    "squared_return": squared_return,
}


def log_vol(var: pd.Series, floor_quantile: float = 0.005) -> pd.Series:
    """log σ̂_t = ½ log(proxy de variance).

    Les valeurs nulles ou négatives (possibles pour Garman-Klass) n'ont pas de
    logarithme : elles sont remplacées par un plancher égal au quantile
    `floor_quantile` des valeurs strictement positives, ce qui évite les
    valeurs aberrantes « −∞ » qui domineraient les moments empiriques.
    """
    v = var.astype(float).copy()
    pos = v[v > 0]
    floor = pos.quantile(floor_quantile)
    v = v.where(v > floor, floor)
    return 0.5 * np.log(v)


def build_proxies(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule tous les proxys disponibles et leurs log-volatilités annualisées."""
    out = pd.DataFrame(index=df.index)
    has_range = df.get("valid_range", pd.Series(True, index=df.index))
    for name, f in PROXIES.items():
        if name != "squared_return" and not has_range.any():
            continue
        v = f(df)
        if name != "squared_return":
            v = v.where(has_range)
        out[name] = v
    out = out.iloc[1:]  # le rendement du premier jour n'existe pas
    return out


def choose_main_proxy(proxies: pd.DataFrame, min_share: float = 0.9) -> str:
    """Parkinson si les plus hauts / plus bas couvrent au moins 90 % des séances,
    sinon le rendement au carré (cas d'un historique limité aux clôtures)."""
    if "parkinson" in proxies and proxies["parkinson"].notna().mean() >= min_share:
        return "parkinson"
    return "squared_return"


def valid_range_span(df: pd.DataFrame, min_share: float = 0.95, max_body: float = 0.25,
                     window: int = 250) -> pd.Timestamp:
    """Première date à partir de laquelle le range est renseigné de manière fiable :
    sur chaque année glissante jusqu'à la fin, au moins `min_share` de séances avec un
    range non nul et au plus `max_body` de séances dont le range se réduit au corps
    de la bougie (signe d'un plus haut / plus bas non renseigné)."""
    share = df["valid_range"].astype(float).rolling(window, min_periods=1).mean()
    bad = share < min_share
    if "body_only" in df:
        bad |= df["body_only"].astype(float).rolling(window, min_periods=1).mean() > max_body
    if not bad.any():
        return df.index[0]
    last_bad = bad[bad].index[-1]
    pos = df.index.get_loc(last_bad)
    return df.index[min(pos + 1, len(df) - 1)]
