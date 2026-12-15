"""Simulation du modèle RFSV (Rough Fractional Stochastic Volatility).

    log σ_t = X_t,   dX_t = ν dW^H_t − α (X_t − θ) dt     (Ornstein-Uhlenbeck fractionnaire)
    d log S_t = σ_t dB_t − ½ σ_t² dt

Le temps est mesuré en jours de bourse et σ est une volatilité journalière.
On simule sur une grille intra-journalière (78 pas de 5 minutes), puis on
reconstruit pour chaque séance l'ouverture, le plus haut, le plus bas, la
clôture et la variance intégrée IV_t = ∫ σ_s² ds. Cela permet de mesurer
exactement le biais que crée l'utilisation d'un proxy journalier au lieu de
la vraie variance intégrée.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter


def fgn_autocov(n: int, h: float) -> np.ndarray:
    k = np.arange(n, dtype=float)
    return 0.5 * ((k + 1) ** (2 * h) - 2 * k ** (2 * h) + np.abs(k - 1) ** (2 * h))


def fgn(n: int, h: float, rng: np.random.Generator | None = None,
        z: np.ndarray | None = None) -> np.ndarray:
    """Bruit gaussien fractionnaire de pas 1 (variance 1) par la méthode exacte de
    Davies-Harte (plongement circulant, O(n log n)). `z` (2n normales) permet
    d'utiliser les mêmes aléas pour plusieurs valeurs de H."""
    gamma = fgn_autocov(n + 1, h)
    row = np.concatenate([gamma[:n + 1], gamma[n - 1:0:-1]])
    lam = np.fft.fft(row).real
    if lam.min() < -1e-8 * lam.max():
        raise ValueError("plongement circulant non défini positif")
    lam = np.clip(lam, 0, None)
    m = len(row)  # 2n
    if z is None:
        rng = rng or np.random.default_rng()
        z = rng.standard_normal(2 * m)
    w = np.sqrt(lam / m) * (z[:m] + 1j * z[m:2 * m])
    return np.fft.fft(w).real[:n]


def fbm(n: int, h: float, t_max: float = 1.0, rng=None) -> np.ndarray:
    """Mouvement brownien fractionnaire sur n pas de [0, t_max] (B_0 = 0 inclus)."""
    inc = fgn(n, h, rng) * (t_max / n) ** h
    return np.concatenate([[0.0], np.cumsum(inc)])


def simulate_rfsv(n_days: int, h: float, nu: float, steps_per_day: int = 78,
                  alpha: float = 1e-3, theta: float = np.log(0.01), rng=None,
                  z_vol: np.ndarray | None = None, z_price: np.ndarray | None = None,
                  ) -> pd.DataFrame:
    """Simule n_days séances et renvoie open/high/low/close, IV et log σ moyen."""
    rng = rng or np.random.default_rng()
    n = n_days * steps_per_day
    dt = 1.0 / steps_per_day
    dw = fgn(n, h, z=z_vol if z_vol is not None else rng.standard_normal(4 * n)) * dt ** h
    # schéma d'Euler  x_{i+1} − θ = (1 − α dt)(x_i − θ) + ν dW^H_i, vectorisé par un filtre AR(1)
    a = alpha * dt
    y = lfilter([nu], [1.0, -(1.0 - a)], dw)
    x = theta + np.concatenate([[0.0], y])
    sig = np.exp(x[:-1])
    zb = z_price if z_price is not None else rng.standard_normal(n)
    dlog = sig * np.sqrt(dt) * zb[:n] - 0.5 * sig ** 2 * dt
    logs = np.concatenate([[np.log(100.0)], np.log(100.0) + np.cumsum(dlog)])
    path = logs.reshape(-1)
    day_open = path[:-1:steps_per_day]
    blocks = np.lib.stride_tricks.sliding_window_view(path, steps_per_day + 1)[::steps_per_day]
    iv = (sig ** 2 * dt).reshape(n_days, steps_per_day).sum(axis=1)
    return pd.DataFrame({
        "open": np.exp(day_open),
        "high": np.exp(blocks.max(axis=1)),
        "low": np.exp(blocks.min(axis=1)),
        "close": np.exp(blocks[:, -1]),
        "iv": iv,
        "valid_range": True,
    })


def common_shocks(n_days: int, steps_per_day: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Aléas communs (vol et prix) pour comparer plusieurs (H, ν) sans bruit de Monte-Carlo."""
    rng = np.random.default_rng(seed)
    n = n_days * steps_per_day
    return rng.standard_normal(4 * n), rng.standard_normal(n)
