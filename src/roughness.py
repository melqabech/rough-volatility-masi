"""Estimation de la régularité (exposant de Hurst H) de la log-volatilité.

1. Méthode de Gatheral, Jaisson et Rosenbaum (2018, « Volatility is rough ») :
       m(q, Δ) = moyenne_t |log σ_{t+Δ} − log σ_t|^q  ∝  Δ^{ζ_q}
   ζ_q est la pente de log m(q, Δ) en log Δ ; si log σ est (localement) un
   mouvement brownien fractionnaire, ζ_q = q H. H est la pente de ζ_q en q.

2. Variogramme corrigé du bruit de mesure. Un proxy journalier s'écrit
       log σ̂_t = log σ_t + ε_t,   ε_t i.i.d. de variance η²,
   d'où  γ(Δ) = E[(log σ̂_{t+Δ} − log σ̂_t)²] = c Δ^{2H} + 2η².
   Négliger 2η² écrase la pente et biaise H vers le bas : l'ajustement non
   linéaire de (c, H, η²) corrige ce biais (cf. Fukasawa, Takabatake, Westphal
   2022 ; Bennedsen, Lunde, Pakkanen 2022).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats


def _as_array(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)] if a.ndim == 1 else a


def moments(x, lags, qs) -> pd.DataFrame:
    """m(q, Δ) pour chaque Δ (lignes) et chaque q (colonnes).
    Les trous (NaN) sont ignorés paire par paire."""
    x = np.asarray(x, dtype=float)
    rows = {}
    for d in lags:
        inc = np.abs(x[d:] - x[:-d])
        inc = inc[np.isfinite(inc)]
        rows[d] = [np.mean(inc ** q) for q in qs]
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(qs)).rename_axis("lag")


def zeta_q(x, lags, qs) -> pd.DataFrame:
    """Pentes ζ_q (et R²) des régressions log m(q,Δ) = a_q + ζ_q log Δ."""
    m = moments(x, lags, qs)
    ld = np.log(np.asarray(lags, dtype=float))
    out = []
    for q in qs:
        res = stats.linregress(ld, np.log(m[q].values))
        out.append({"q": q, "zeta": res.slope, "intercept": res.intercept,
                    "r2": res.rvalue ** 2, "se": res.stderr})
    return pd.DataFrame(out)


def estimate_h_gjr(x, lags, qs) -> dict:
    """Estimateur GJR : ζ_q = H q (régression sans constante)."""
    z = zeta_q(x, lags, qs)
    q = z["q"].values
    h = float(np.sum(q * z["zeta"].values) / np.sum(q * q))
    lin = float(np.max(np.abs(z["zeta"].values / q - h)))  # écart à la monofractalité
    return {"H": h, "H_q2": float(z.loc[z["q"] == 2.0, "zeta"].iloc[0] / 2)
            if 2.0 in list(q) else np.nan, "zeta": z, "max_dev": lin}


def variogram(x, lags) -> np.ndarray:
    return moments(x, lags, [2.0])[2.0].values


def fit_variogram_noise(x, lags) -> dict:
    """Ajuste γ(Δ) = c Δ^{2H} + 2η² par moindres carrés pondérés (en relatif).

    Renvoie H, c, η² ainsi que H_naive (pente log-log sans terme de bruit sur
    les mêmes décalages) pour comparaison.
    """
    lags = np.asarray(lags, dtype=float)
    g = variogram(x, lags.astype(int))

    def resid(p):
        c, h, eta2 = p
        return (c * lags ** (2 * h) + 2 * eta2) / g - 1.0

    naive = stats.linregress(np.log(lags), np.log(g)).slope / 2
    best = None
    for h0 in (0.05, 0.15, 0.3, 0.5):
        for share in (0.2, 0.5, 0.8):
            eta0 = share * g[0] / 2
            c0 = max(g[0] - 2 * eta0, 1e-8)
            r = optimize.least_squares(resid, x0=[c0, h0, eta0],
                                       bounds=([1e-10, 0.005, 0.0], [10.0, 0.999, 10.0]))
            if best is None or r.cost < best.cost:
                best = r
    c, h, eta2 = best.x
    noise_share = 2 * eta2 / g[0]
    return {"H": float(h), "c": float(c), "eta2": float(eta2),
            "noise_share_lag1": float(noise_share), "H_naive": float(naive),
            "rmse_rel": float(np.sqrt(np.mean(best.fun ** 2)))}


def subperiod_h(series: pd.Series, n_blocks: int, estimator) -> pd.DataFrame:
    """H estimé sur n_blocks sous-périodes disjointes de même longueur :
    donne un intervalle de confiance robuste à la dépendance de long terme."""
    s = series.dropna()
    edges = np.linspace(0, len(s), n_blocks + 1).astype(int)
    rows = []
    for i in range(n_blocks):
        b = s.iloc[edges[i]:edges[i + 1]]
        rows.append({"start": b.index[0], "end": b.index[-1], "n": len(b),
                     "H": estimator(b.values)})
    return pd.DataFrame(rows)


def ci_from_blocks(h_values, level=0.95) -> tuple[float, float, float]:
    h = np.asarray(h_values, dtype=float)
    k = len(h)
    m, s = h.mean(), h.std(ddof=1)
    t = stats.t.ppf(0.5 + level / 2, k - 1)
    return float(m), float(m - t * s / np.sqrt(k)), float(m + t * s / np.sqrt(k))


def rolling_h(series: pd.Series, window: int, step: int, estimator) -> pd.Series:
    s = series.dropna()
    idx, vals = [], []
    for end in range(window, len(s) + 1, step):
        idx.append(s.index[end - 1])
        vals.append(estimator(s.values[end - window:end]))
    return pd.Series(vals, index=idx, name="H")


def scaled_increments(x, lags, h) -> dict:
    """Incréments Δ log σ normalisés par Δ^H : sous l'hypothèse fBm, leurs lois
    se superposent pour tous les Δ (figure 'auto-similarité' de GJR)."""
    x = np.asarray(x, dtype=float)
    out = {}
    for d in lags:
        inc = x[d:] - x[:-d]
        inc = inc[np.isfinite(inc)]
        out[d] = (inc - inc.mean()) / d ** h
    return out
