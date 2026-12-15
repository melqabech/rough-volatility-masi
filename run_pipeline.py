"""Pipeline complet : la volatilité du MASI est-elle rugueuse ?

Usage :  python run_pipeline.py          (≈ 5 min sur 4 cœurs)
         python run_pipeline.py --fast   (moins de simulations, pour tester)
Produit : data/processed/, reports/figures/, reports/tables/, reports/results.json
Le rapport PDF se compile ensuite avec  python -m src.report
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config as C
from src import data_loading as DL
from src import forecasting as F
from src import inference as II
from src import roughness as R
from src import volatility_proxies as V
from src.plots import color, save, setup

warnings.filterwarnings("ignore")
setup()
FAST = "--fast" in sys.argv
T0 = time.time()
RESULTS: dict = {"markets": {}}


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def table(df: pd.DataFrame, name: str, index=False):
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=index, float_format="%.6g")
    return df


def gjr(x):
    return R.estimate_h_gjr(x, C.LAGS, C.QS)["H"]


# ------------------------------------------------------------------ 1. Données
def load():
    DL.export_benchmark_data()
    markets = DL.load_available_markets()
    if not markets:
        raise SystemExit("Aucune donnée dans data/raw/")
    for k, m in markets.items():
        df = m["data"]
        start = V.valid_range_span(df) if df["valid_range"].any() else df.index[0]
        prox = V.build_proxies(df.loc[start:])
        main = V.choose_main_proxy(prox)
        if main == "squared_return":       # pas de range fiable : tout l'historique
            prox = V.build_proxies(df)
        lv = V.log_vol(prox[main].dropna())
        m.update(proxies=prox, main_proxy=main, logvol=lv, start_used=str(lv.index[0].date()))
        m["log"]["n_used"] = int(len(lv))
        out = prox.copy()
        out["logvol_main"] = lv
        out.to_csv(C.DATA_PROCESSED / f"{k.lower()}_proxies.csv", float_format="%.8g")
        log(f"{k:7s} {m['log']['start']} → {m['log']['end']} | proxy={main} "
            f"| {len(lv)} obs utilisées depuis {m['start_used']}")
    markets = {k: m for k, m in markets.items() if len(m["logvol"]) >= C.MIN_OBS}
    vix = DL.read_ohlc(C.DATA_RAW / "vix.csv")["close"]
    return markets, vix


def plot_overview(markets):
    n = len(markets)
    fig, axes = plt.subplots(n, 2, figsize=(11, 2.3 * n), squeeze=False)
    for i, (k, m) in enumerate(markets.items()):
        c = color(k)
        px = m["data"]["close"].loc[m["logvol"].index[0]:]
        axes[i, 0].plot(px.index, px.values, color=c, lw=1.2)
        axes[i, 0].set_ylabel(k)
        ann = np.exp(m["logvol"]) * np.sqrt(252) * 100
        axes[i, 1].plot(ann.index, ann.values, color=c, lw=0.5, alpha=0.5)
        axes[i, 1].plot(ann.index, ann.rolling(21).median(), color=c, lw=1.5)
        axes[i, 1].set_yscale("log")
        axes[i, 1].set_ylabel("vol. ann. (%)")
    axes[0, 0].set_title("Niveau de l'indice")
    axes[0, 1].set_title("Volatilité journalière (proxy) et médiane mobile 21 j")
    fig.tight_layout()
    save(fig, "01_indices_et_volatilite")


# ------------------------------------------------------------------ 2. Simulations
def simulation_table():
    path = C.DATA_PROCESSED / ("ii_table_fast.npz" if FAST else "ii_table.npz")
    bias_path = C.TABLE_DIR / "simulation_biais_estimateurs.csv"
    if path.exists() and bias_path.exists():
        z = np.load(path)
        tab = {"h_grid": z["h_grid"], "nu_grid": z["nu_grid"], "lags": z["lags"],
               "table": {p: z[p] for p in II.PROXY_FUNCS}, "bias": pd.read_csv(bias_path)}
        log("table d'inférence indirecte chargée depuis le cache")
        return tab
    log("simulation RFSV sur la grille (H, ν) …")
    tab = II.build_table(reps=1 if FAST else C.II_REPS)
    np.savez(path, h_grid=tab["h_grid"], nu_grid=tab["nu_grid"], lags=tab["lags"], **tab["table"])
    table(tab["bias"], "simulation_biais_estimateurs")
    log("table simulée")
    return tab


def plot_bias(tab):
    b = tab["bias"]
    nu_ref = min(tab["nu_grid"], key=lambda v: abs(v - 0.35))
    g = b[np.isclose(b["nu"], nu_ref)].groupby("H_true").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot([0, 0.6], [0, 0.6], color=C.TEXT_2, lw=1, ls="--")
    ax.text(0.44, 0.40, "estimation parfaite", color=C.TEXT_2, fontsize=8, rotation=37)
    specs = [("H_gjr_iv", "GJR sur la vraie variance intégrée", "#257de0", "o"),
             ("H_gjr_parkinson", "GJR sur le proxy de Parkinson (naïf)", "#f47230", "s"),
             ("H_noisefit_parkinson", "Variogramme corrigé du bruit", "#00b894", "^")]
    for col, lab, c, mk in specs:
        ax.plot(g.index, g[col], color=c, marker=mk, ms=7, label=lab)
    ax.set_xlabel("H vrai (simulation RFSV)")
    ax.set_ylabel("H estimé (moyenne des répétitions)")
    ax.set_title(rf"Biais des estimateurs directs ($\nu$ = {nu_ref:.2f}, {C.SIM_DAYS} séances)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0, 0.6), ax.set_ylim(0, 0.65)
    save(fig, "05_biais_estimateurs_simulation")
    table(g.reset_index(), "biais_par_H")
    RESULTS["simulation_bias_nu"] = float(nu_ref)
    RESULTS["simulation_bias"] = g.reset_index().round(4).to_dict(orient="list")


# ------------------------------------------------------------------ 3. Estimation
def estimate_market(k, m, tab):
    x = m["logvol"]
    proxy = m["main_proxy"] if m["main_proxy"] in II.PROXY_FUNCS else "parkinson"
    g = R.estimate_h_gjr(x.values, C.LAGS, C.QS)
    nf = R.fit_variogram_noise(x.values, C.LAGS_SHORT)
    nb = 10 if FAST else C.II_BOOT
    # Spécification A : seul le bruit « brownien » du proxy (reproduit par la simulation)
    ii = II.estimate(x.values, tab, proxy, extra_noise=False)
    boot = II.parametric_bootstrap(ii["H"], ii["nu"], len(x), tab, proxy, n_boot=nb)
    # bootstrap de A ré-estimé avec la même spécification
    se_h = float(boot[:, 0].std(ddof=1))
    bias_h = float(boot[:, 0].mean() - ii["H"])
    # Spécification B : + bruit de microstructure i.i.d. de variance κ² (libre)
    iib = II.estimate(x.values, tab, proxy, extra_noise=True)
    bootb = II.parametric_bootstrap(iib["H"], iib["nu"], len(x), tab, proxy, n_boot=nb,
                                    kappa2=iib["kappa2"], extra_noise=True)
    se_hb = float(bootb[:, 0].std(ddof=1))
    # test conservateur : on retient la spécification qui donne le H le plus élevé
    h_max, se_max = max((ii["H"], se_h), (iib["H"], se_hb))
    z = (0.5 - h_max) / se_max
    blocks = R.subperiod_h(x, 4, gjr)
    _, lo, hi = R.ci_from_blocks(blocks["H"])
    by_proxy = {p: gjr(V.log_vol(m["proxies"][p].dropna()).values)
                for p in m["proxies"].columns}
    roll = R.rolling_h(x, C.ROLL_WINDOW, C.ROLL_STEP,
                       lambda a: II.estimate(a, tab, proxy, extra_noise=False)["H"])
    res = {
        "label": m["label"], "group": m["group"], "file": m["file"], "proxy": m["main_proxy"],
        "start": m["start_used"], "end": m["log"]["end"], "n_obs": int(len(x)),
        "cleaning": m["log"],
        "ret_ac1": float(np.log(m["data"]["close"]).diff().loc[x.index[0]:].autocorr(1)),
        "open_eq_prev_close": float(np.isclose(m["data"]["open"], m["data"]["close"].shift()).mean()),
        "H_gjr": g["H"], "H_gjr_q2": g["H_q2"], "gjr_max_dev": g["max_dev"],
        "H_gjr_blocks_ci": [lo, hi],
        "zeta": g["zeta"][["q", "zeta", "r2"]].round(4).to_dict(orient="list"),
        "H_noisefit": nf["H"], "noise_share_lag1": nf["noise_share_lag1"],
        "H_ii": ii["H"], "nu_ii": ii["nu"], "ii_at_bound": ii["at_bound"],
        "H_ii_se": se_h, "H_ii_ci": [ii["H"] - 1.96 * se_h, ii["H"] + 1.96 * se_h],
        "H_ii_boot_bias": bias_h,
        "nu_ii_se": float(boot[:, 1].std(ddof=1)),
        "H_iib": iib["H"], "nu_iib": iib["nu"], "kappa2_iib": iib["kappa2"],
        "H_iib_se": se_hb, "H_iib_ci": [iib["H"] - 1.96 * se_hb, iib["H"] + 1.96 * se_hb],
        "iib_at_bound": iib["at_bound"],
        "test_H_lt_half_z": float(z), "test_H_lt_half_p": float(stats.norm.sf(z)),
        "H_gjr_by_proxy": by_proxy,
        "H_rolling_min": float(roll.min()), "H_rolling_max": float(roll.max()),
    }
    m.update(gjr=g, ii=ii, iib=iib, roll=roll, boot=boot)
    return res


def plot_moments(markets):
    n = len(markets)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.5 * rows), squeeze=False)
    qcols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
    for ax, (k, m) in zip(axes.flat, markets.items()):
        mom = R.moments(m["logvol"].values, C.LAGS, C.QS)
        ld = np.log(mom.index.values)
        for q, c in zip(C.QS, qcols):
            z = m["gjr"]["zeta"].set_index("q").loc[q]
            ax.plot(ld, np.log(mom[q]), "o", ms=3, color=c)
            ax.plot(ld, z["intercept"] + z["zeta"] * ld, color=c, lw=1.2,
                    label=f"q={q:g}  ζ={z['zeta']:.3f}")
        ax.set_title(k)
        ax.set_xlabel("log Δ (jours)")
        ax.legend(fontsize=7, loc="lower right")
    axes.flat[0].set_ylabel("log m(q, Δ)")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, "02_moments_loglog")


def plot_zeta(markets):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    qs = np.array(C.QS)
    for k, m in markets.items():
        z = m["gjr"]["zeta"]
        ax.plot(z["q"], z["zeta"], "o-", color=color(k), ms=8,
                label=f"{k} (H_GJR = {m['gjr']['H']:.3f})")
    ax.plot(qs, 0.5 * qs, color=C.TEXT_2, ls="--", lw=1)
    ax.text(2.55, 1.35, "ζ_q = q/2 (brownien, H = 0,5)", color=C.TEXT_2, fontsize=8)
    ax.set_xlabel("q")
    ax.set_ylabel("ζ_q")
    ax.set_title("Exposants d'échelle ζ_q : linéaires en q (monofractalité)")
    ax.legend(fontsize=8)
    save(fig, "03_zeta_q")


def plot_scaled_increments(k, m):
    h = m["gjr"]["H"]
    lags = [1, 5, 20, 50]
    inc = R.scaled_increments(m["logvol"].values, lags, h)
    fig, axes = plt.subplots(1, len(lags), figsize=(12, 3), sharey=True)
    for ax, d in zip(axes, lags):
        v = inc[d]
        ax.hist(v, bins=60, density=True, color=color(k), alpha=0.55, edgecolor="white", lw=0.4)
        xs = np.linspace(v.min(), v.max(), 200)
        ax.plot(xs, stats.norm.pdf(xs, 0, v.std()), color=C.TEXT, lw=1.4)
        ax.set_title(f"Δ = {d} j   (écart-type {v.std():.2f})", fontsize=9)
    axes[0].set_ylabel("densité")
    fig.suptitle(f"{k} : incréments de log σ normalisés par Δ^H (H = {h:.2f}) et loi normale ajustée",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, f"04_increments_normalises_{k.lower()}")


def plot_ii_fit(markets, tab):
    n = len(markets)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.3 * rows), squeeze=False)
    ld = np.log(tab["lags"])
    for ax, (k, m) in zip(axes.flat, markets.items()):
        ii = m["ii"]
        ax.plot(ld, ii["target_logvar"], "o", ms=4, color=color(k), label="données")
        ax.plot(ld, ii["fitted_logvar"], color=C.TEXT, lw=1.5,
                label=rf"A : H={ii['H']:.3f}, $\nu$={ii['nu']:.2f}")
        iib = m["iib"]
        ax.plot(ld, iib["fitted_logvar"], color=C.TEXT_2, lw=1.5, ls="--",
                label=rf"B : H={iib['H']:.3f}, $\nu$={iib['nu']:.2f}, $\kappa^2$={iib['kappa2']:.3f}")
        ax.set_title(k)
        ax.set_xlabel("log Δ")
        ax.legend(fontsize=7, loc="lower right")
    axes.flat[0].set_ylabel("log γ(Δ) du log-proxy")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, "06_inference_indirecte_ajustement")


def plot_h_summary(res):
    keys = list(res)
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(keys) + 1.8))
    y = np.arange(len(keys))[::-1]
    for yi, k in zip(y, keys):
        r = res[k]
        ax.errorbar(r["H_ii"], yi + 0.15, xerr=1.96 * r["H_ii_se"], fmt="o", ms=9,
                    color=color(k), ecolor=color(k), elinewidth=2, capsize=4)
        ax.errorbar(r["H_iib"], yi - 0.15, xerr=1.96 * r["H_iib_se"], fmt="s", ms=8,
                    mfc="white", mec=color(k), mew=2, ecolor=color(k), elinewidth=1.5, capsize=4)
        ax.plot(r["H_gjr"], yi - 0.4, marker="|", ms=12, mew=2, color=C.TEXT_2, ls="none")
    ax.plot([], [], "o", color=C.TEXT, label="II, spéc. A : bruit du proxy seul (IC 95 %)")
    ax.plot([], [], "s", mfc="white", mec=C.TEXT, mew=2, color=C.TEXT,
            label="II, spéc. B : + bruit de microstructure (IC 95 %)")
    ax.plot([], [], marker="|", ms=12, mew=2, color=C.TEXT_2, ls="none", label="GJR naïf sur le proxy")
    ax.axvline(0.5, color=C.TEXT_2, ls="--", lw=1)
    ax.text(0.495, y.max() + 0.45, "H = 0,5 (brownien)", ha="right", fontsize=8, color=C.TEXT_2)
    ax.set_yticks(y)
    ax.set_yticklabels([res[k]["label"] for k in keys])
    ax.set_xlim(0, 0.7)
    ax.set_ylim(-0.9, y.max() + 0.8)
    ax.set_xlabel("exposant de Hurst H de la log-volatilité")
    ax.set_title("Rugosité estimée par marché")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "07_synthese_H")


def plot_rolling(markets):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k, m in markets.items():
        r = m["roll"]
        ax.plot(r.index, r.values, color=color(k), lw=1.6, label=k)
    ax.axhline(0.5, color=C.TEXT_2, ls="--", lw=1)
    ax.set_ylabel("H (inférence indirecte)")
    ax.set_title(f"H estimé sur fenêtre glissante de {C.ROLL_WINDOW} séances (≈ 3 ans)")
    ax.legend(fontsize=8, ncol=min(len(markets), 5))
    ax.set_ylim(0, 0.6)
    save(fig, "08_H_glissant")


# ------------------------------------------------------------------ 4. Prévision
def forecasting(markets):
    rows = []
    for k, m in markets.items():
        ev = F.evaluate(2 * m["logvol"], None, C.FORECAST_HORIZONS, C.TEST_FRACTION)
        ev.insert(0, "market", k)
        rows.append(ev)
    fc = table(pd.concat(rows), "prevision_hors_echantillon")
    keys = list(markets)
    fig, axes = plt.subplots(1, len(C.FORECAST_HORIZONS), figsize=(12, 3.6))
    models = ["RFSV", "HAR", "AR(1)"]
    mcol = {"RFSV": "#257de0", "HAR": "#f47230", "AR(1)": "#00b894"}
    w = 0.26
    for ax, d in zip(axes, C.FORECAST_HORIZONS):
        sub = fc[fc["horizon"] == d].set_index(["market", "model"])
        for j, mod in enumerate(models):
            vals = [sub.loc[(k, mod), "mse_ratio"] for k in keys]
            ax.bar(np.arange(len(keys)) + (j - 1) * w, vals, width=w - 0.03,
                   color=mcol[mod], label=mod)
        ax.set_xticks(np.arange(len(keys)))
        ax.set_xticklabels(keys, fontsize=8)
        ax.set_title(f"horizon Δ = {d} j")
        ax.set_ylim(0, 1.08 * sub["mse_ratio"].loc[(slice(None), models)].max())
        ax.axhline(1.0, color=C.TEXT_2, lw=1, ls=":")
    axes[0].set_ylabel("MSE / variance de la cible")
    axes[0].legend(fontsize=8)
    fig.suptitle("Prévision hors échantillon de la log-variance (30 % finaux)", fontweight="bold")
    fig.tight_layout()
    save(fig, "09_prevision")
    return fc


# ------------------------------------------------------------------ 5. VIX
def vix_analysis(vix):
    x = np.log(vix.dropna().values)
    g = R.estimate_h_gjr(x, C.LAGS, C.QS)
    RESULTS["vix"] = {"start": str(vix.index.min().date()), "end": str(vix.index.max().date()),
                      "n_obs": int(len(x)), "H_gjr": g["H"]}
    log(f"VIX (vol. implicite, sans bruit de proxy) : H_GJR = {g['H']:.3f}")


def common_period(markets, tab):
    start = max(m["logvol"].index[0] for m in markets.values())
    end = min(m["logvol"].index[-1] for m in markets.values())
    out = {"start": str(start.date()), "end": str(end.date())}
    if (end - start).days < 3 * 365:
        out["note"] = "chevauchement insuffisant (< 3 ans)"
        RESULTS["common_period"] = out
        return
    for k, m in markets.items():
        x = m["logvol"].loc[start:end]
        proxy = m["main_proxy"] if m["main_proxy"] in II.PROXY_FUNCS else "parkinson"
        out[k] = {"n": int(len(x)), "H_ii": II.estimate(x.values, tab, proxy, extra_noise=False)["H"],
                  "H_iib": II.estimate(x.values, tab, proxy, extra_noise=True)["H"], "H_gjr": gjr(x.values)}
    RESULTS["common_period"] = out


# ------------------------------------------------------------------ main
def main():
    markets, vix = load()
    plot_overview(markets)
    tab = simulation_table()
    plot_bias(tab)
    res = {}
    for k, m in markets.items():
        res[k] = estimate_market(k, m, tab)
        r = res[k]
        log(f"{k:7s} H_GJR={r['H_gjr']:.3f}  H_bruit={r['H_noisefit']:.3f}  "
            f"H_A={r['H_ii']:.3f} ± {1.96 * r['H_ii_se']:.3f}  ν={r['nu_ii']:.2f}  "
            f"H_B={r['H_iib']:.3f} ± {1.96 * r['H_iib_se']:.3f}  κ²={r['kappa2_iib']:.3f}  "
            f"p(H<0,5)={r['test_H_lt_half_p']:.2g}")
    RESULTS["markets"] = res
    plot_moments(markets)
    plot_zeta(markets)
    for k in markets:
        plot_scaled_increments(k, markets[k])
    plot_ii_fit(markets, tab)
    plot_h_summary(res)
    plot_rolling(markets)
    common_period(markets, tab)
    vix_analysis(vix)
    fc = forecasting(markets)
    RESULTS["forecast"] = fc.round(4).to_dict(orient="records")
    summary = pd.DataFrame([{
        "marché": r["label"], "début": r["start"], "fin": r["end"], "n": r["n_obs"],
        "proxy": r["proxy"], "H_GJR": r["H_gjr"], "H_bruit": r["H_noisefit"],
        "H_II": r["H_ii"], "IC95_bas": r["H_ii_ci"][0], "IC95_haut": r["H_ii_ci"][1],
        "nu_II": r["nu_ii"], "H_IIB": r["H_iib"], "IC95B_bas": r["H_iib_ci"][0],
        "IC95B_haut": r["H_iib_ci"][1], "kappa2_B": r["kappa2_iib"], "p_H<0.5": r["test_H_lt_half_p"]} for r in res.values()])
    table(summary, "synthese_H")
    RESULTS["runtime_s"] = round(time.time() - T0, 1)
    RESULTS["fast_mode"] = FAST
    with open(C.REPORT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=2, ensure_ascii=False, default=float)
    print(summary.round(3).to_string(index=False))
    log("terminé")


if __name__ == "__main__":
    main()
