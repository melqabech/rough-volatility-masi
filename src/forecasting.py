"""Prévision de la log-variance : prédicteur RFSV contre HAR, AR(1) et marche aléatoire.

Prédicteur RFSV (Gatheral, Jaisson, Rosenbaum 2018, éq. 5.1, discrétisé) :
    Ê[log v_{t+Δ} | F_t] = Σ_{k≥0} w_k log v_{t−k},
    w_k ∝ 1 / ((k + ½ + Δ) (k + ½)^{H+½}),   Σ w_k = 1.
Le seul paramètre est H : la mémoire est longue et décroît en loi de puissance.

HAR (Corsi 2009) : log v_{t+Δ} = β0 + βd log v_t + βw moy_5 + βm moy_22 + ε,
estimé par MCO sur l'échantillon d'apprentissage.

La cible est le log-proxy observé à t+Δ. Le bruit de mesure du proxy étant
indépendant des prévisions, il ajoute la même constante à l'erreur
quadratique de tous les modèles : le classement des modèles est préservé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

LOOKBACK = 500


def rfsv_weights(h: float, horizon: int, n: int = LOOKBACK) -> np.ndarray:
    k = np.arange(n) + 0.5
    w = 1.0 / ((k + horizon) * k ** (h + 0.5))
    return w / w.sum()


def rfsv_forecast(x: np.ndarray, h: float, horizon: int, n: int = LOOKBACK) -> np.ndarray:
    """Prévision faite en t (pour t+horizon) ; NaN tant que l'historique est < n."""
    w = rfsv_weights(h, horizon, n)
    out = np.full(len(x), np.nan)
    # convolution : out[t] = Σ_k w_k x[t-k]
    conv = np.convolve(x, w, mode="full")[:len(x)]
    out[n - 1:] = conv[n - 1:]
    return out


def har_design(x: np.ndarray) -> np.ndarray:
    s = pd.Series(x)
    return np.column_stack([np.ones(len(x)), s.values,
                            s.rolling(5).mean().values, s.rolling(22).mean().values])


H_GRID = np.round(np.arange(0.01, 0.51, 0.01), 2)


def select_h(x: np.ndarray, y: np.ndarray, horizon: int, train_end: int) -> float:
    """H du prédicteur RFSV choisi sur l'échantillon d'apprentissage seulement."""
    tr = slice(LOOKBACK, train_end)
    best = min(H_GRID, key=lambda h: np.nanmean(
        (y[tr] - rfsv_forecast(x, h, horizon)[tr]
         - np.nanmean(y[tr] - rfsv_forecast(x, h, horizon)[tr])) ** 2))
    return float(best)


def evaluate(logvar: pd.Series, h: float | None, horizons, test_fraction: float = 0.3) -> pd.DataFrame:
    """Erreurs quadratiques moyennes hors échantillon et test de Diebold-Mariano
    (RFSV contre HAR, erreurs-types HAC de Newey-West). Si h vaut None, H est
    choisi sur l'échantillon d'apprentissage (pour chaque horizon)."""
    x = logvar.dropna().values
    n = len(x)
    split = int(n * (1 - test_fraction))
    rows = []
    for d in horizons:
        y = np.full(n, np.nan)
        y[:-d] = x[d:]
        pred = {}
        h_d = select_h(x, y, d, split - d) if h is None else h
        pred["RFSV"] = rfsv_forecast(x, h_d, d)
        # biais de niveau du prédicteur (moyenne sur l'apprentissage, sans regarder le test)
        tr = slice(LOOKBACK, split - d)
        pred["RFSV"] = pred["RFSV"] + np.nanmean(y[tr] - pred["RFSV"][tr])
        X = har_design(x)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        idx_tr = np.where(ok & (np.arange(n) < split - d))[0]
        beta = np.linalg.lstsq(X[idx_tr], y[idx_tr], rcond=None)[0]
        pred["HAR"] = X @ beta
        a = stats.linregress(x[idx_tr], y[idx_tr])
        pred["AR(1)"] = a.intercept + a.slope * x
        pred["Marche aléatoire"] = x.copy()
        test = np.arange(n) >= split
        test &= np.isfinite(y) & np.all([np.isfinite(p) for p in pred.values()], axis=0)
        var_y = np.var(y[test])
        e = {k: (y - p)[test] for k, p in pred.items()}
        dm = _diebold_mariano(e["RFSV"], e["HAR"], lag=max(d, 5))
        for k, err in e.items():
            rows.append({"horizon": d, "model": k, "mse": float(np.mean(err ** 2)),
                         "mse_ratio": float(np.mean(err ** 2) / var_y),
                         "n_test": int(test.sum()), "H_used": h_d if k == "RFSV" else np.nan,
                         "dm_stat_vs_har": dm[0] if k == "RFSV" else np.nan,
                         "dm_pvalue_vs_har": dm[1] if k == "RFSV" else np.nan})
    return pd.DataFrame(rows)


def _diebold_mariano(e1, e2, lag: int) -> tuple[float, float]:
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    dc = d - d.mean()
    lrv = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    stat = d.mean() / np.sqrt(lrv / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))
