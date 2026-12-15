"""Inférence indirecte : estimer (H, ν) en tenant compte du proxy journalier.

Les estimateurs directs appliqués à un proxy journalier sont biaisés :
- le bruit de mesure du proxy (Parkinson ou r²) aplatit le variogramme → H sous-estimé ;
- l'agrégation sur la séance (IV = ∫ σ² ds) lisse la trajectoire → H surestimé
  quand H est petit ;
- la discrétisation du plus haut / plus bas (cotations non continues) ajoute
  un biais de niveau.
Plutôt que de corriger chacun de ces effets analytiquement, on simule le modèle
RFSV sur une grille intra-journalière, on calcule EXACTEMENT le même proxy
journalier que sur les données, et l'on choisit (H, ν) tels que le
variogramme simulé du log-proxy coïncide avec le variogramme empirique
(Gouriéroux, Monfort, Renault 1993 ; idée appliquée à la volatilité rugueuse
par Bolko, Christensen, Pakkanen, Veliyev 2023 avec la GMM).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import interpolate, optimize

from . import config as C
from . import roughness as R
from . import simulation as S
from . import volatility_proxies as V

PROXY_FUNCS = {"parkinson": V.parkinson, "squared_return": V.squared_return}


def build_table(h_grid=None, nu_grid=None, reps=None, n_days=None, steps=None,
                lags=None, seed=C.SEED) -> dict:
    """Variogrammes moyens du log-proxy simulé sur la grille (H, ν).

    Renvoie un dict avec, pour chaque proxy, un tableau [len(H), len(ν), len(lags)]
    de log γ(Δ), ainsi que les estimateurs naïfs et 'vrais' (sur IV) pour l'étude
    de biais."""
    h_grid = np.asarray(h_grid or C.II_H_GRID)
    nu_grid = np.asarray(nu_grid or C.II_NU_GRID)
    reps, n_days = reps or C.II_REPS, n_days or C.SIM_DAYS
    steps, lags = steps or C.INTRADAY_STEPS, np.asarray(lags or C.II_LAGS)
    tab = {p: np.zeros((len(h_grid), len(nu_grid), len(lags))) for p in PROXY_FUNCS}
    bias_rows = []
    for r in range(reps):
        zv, zp = S.common_shocks(n_days, steps, seed + r)
        for i, h in enumerate(h_grid):
            for j, nu in enumerate(nu_grid):
                d = S.simulate_rfsv(n_days, h, nu, steps, z_vol=zv, z_price=zp)
                for p, f in PROXY_FUNCS.items():
                    lv = V.log_vol(f(d).iloc[1:] if p == "squared_return" else f(d))
                    tab[p][i, j] += np.log(R.variogram(lv.values, lags)) / reps
                lv_p = V.log_vol(V.parkinson(d)).values
                lv_iv = 0.5 * np.log(d["iv"].values)
                bias_rows.append({
                    "rep": r, "H_true": h, "nu": nu,
                    "H_gjr_iv": R.estimate_h_gjr(lv_iv, C.LAGS, C.QS)["H"],
                    "H_gjr_parkinson": R.estimate_h_gjr(lv_p, C.LAGS, C.QS)["H"],
                    "H_noisefit_parkinson": R.fit_variogram_noise(lv_p, C.LAGS_SHORT)["H"],
                })
    return {"h_grid": h_grid, "nu_grid": nu_grid, "lags": lags, "table": tab,
            "bias": pd.DataFrame(bias_rows)}


def _interpolator(table: dict, proxy: str):
    return interpolate.RegularGridInterpolator(
        (table["h_grid"], np.log(table["nu_grid"])), table["table"][proxy], method="linear")


def estimate(logvol, table: dict, proxy: str = "parkinson", extra_noise: bool = True) -> dict:
    """(H, ν, κ²) minimisant Σ_Δ (log γ_emp(Δ) − log[γ_sim(Δ; H, ν) + 2κ²])².

    κ² est la variance d'un bruit de mesure SUPPLÉMENTAIRE, i.i.d., sur le log-proxy,
    au-delà du bruit « brownien » que la simulation reproduit déjà : cotation
    discontinue, cours périmés dans l'indice, ouverture recopiée de la veille, pas de
    cotation. Un bruit i.i.d. indépendant ajoute exactement 2κ² au variogramme, ce
    qui évite de le simuler. Sur un marché liquide, on attend κ² ≈ 0.
    """
    target = np.log(R.variogram(np.asarray(logvol, float), table["lags"]))
    f = _interpolator(table, proxy)
    hg, lng = table["h_grid"], np.log(table["nu_grid"])
    kmax = float(np.exp(target[0]) / 2)

    def model(p):
        g = np.exp(f([[p[0], p[1]]])[0])
        return np.log(g + 2 * (p[2] if extra_noise else 0.0))

    def loss(p):
        return float(np.sum((model(p) - target) ** 2))

    starts = [(h, l, k * kmax) for h in hg for l in lng
              for k in ((0.0, 0.3, 0.6) if extra_noise else (0.0,))]
    best = sorted(starts, key=loss)[:5]
    res = min((optimize.minimize(loss, x0=list(p0), method="L-BFGS-B",
                                 bounds=[(hg[0], hg[-1]), (lng[0], lng[-1]), (0.0, kmax)])
               for p0 in best), key=lambda r: r.fun)
    h, lnu, k2 = res.x
    at_bound = bool(np.isclose(h, hg[0]) or np.isclose(h, hg[-1])
                    or np.isclose(lnu, lng[0]) or np.isclose(lnu, lng[-1]))
    return {"H": float(h), "nu": float(np.exp(lnu)), "kappa2": float(k2 if extra_noise else 0.0),
            "loss": float(res.fun), "at_bound": at_bound,
            "fitted_logvar": model(res.x), "target_logvar": target}


def parametric_bootstrap(h: float, nu: float, n_days: int, table: dict,
                         proxy: str = "parkinson", n_boot: int = C.II_BOOT,
                         seed: int = C.SEED + 1, kappa2: float = 0.0,
                         extra_noise: bool = False) -> np.ndarray:
    """Erreur-type de l'estimateur : on simule B échantillons de même longueur que
    les données au point estimé, et l'on ré-estime (H, ν) sur chacun."""
    rng = np.random.default_rng(seed)
    f = PROXY_FUNCS[proxy]
    out = []
    for _ in range(n_boot):
        d = S.simulate_rfsv(n_days, h, nu, C.INTRADAY_STEPS, rng=rng)
        v = f(d)
        lv = V.log_vol(v.iloc[1:] if proxy == "squared_return" else v).values
        lv = lv + rng.normal(0.0, np.sqrt(kappa2), len(lv))
        e = estimate(lv, table, proxy, extra_noise=extra_noise)
        out.append((e["H"], e["nu"], e["kappa2"]))
    return np.array(out)
