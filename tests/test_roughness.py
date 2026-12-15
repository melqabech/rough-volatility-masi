"""Tests unitaires : simulation, estimateurs, proxys, chargement et prévision."""
import numpy as np
import pandas as pd
import pytest

from src import data_loading as DL
from src import forecasting as F
from src import roughness as R
from src import simulation as S
from src import volatility_proxies as V

LAGS = list(range(1, 51))
QS = [0.5, 1.0, 1.5, 2.0, 3.0]


# ---------------------------------------------------------------- simulation
@pytest.mark.parametrize("h", [0.1, 0.3, 0.5, 0.7])
def test_fgn_autocovariance(h):
    """La covariance empirique du fGn simulé retrouve la covariance théorique."""
    rng = np.random.default_rng(0)
    x = np.concatenate([S.fgn(4096, h, rng) for _ in range(20)])
    theo = S.fgn_autocov(4, h)
    emp = [np.mean(x[: len(x) - k] * x[k:]) for k in range(4)]
    assert np.allclose(emp, theo, atol=0.03)


def test_fbm_scaling():
    """Var(B^H_1) = 1 pour le mBf simulé sur [0, 1]."""
    rng = np.random.default_rng(1)
    ends = [S.fbm(256, 0.2, 1.0, rng)[-1] for _ in range(2000)]
    assert abs(np.var(ends) - 1.0) < 0.1


@pytest.mark.parametrize("h", [0.05, 0.15, 0.3, 0.5, 0.75])
def test_gjr_recovers_h_on_fbm(h):
    """Sur un mBf observé sans bruit, l'estimateur GJR retrouve H."""
    x = np.cumsum(S.fgn(20000, h, np.random.default_rng(2)))
    est = R.estimate_h_gjr(x, LAGS, QS)
    assert abs(est["H"] - h) < 0.03
    assert est["max_dev"] < 0.05          # ζ_q / q quasi constant : monofractal


def test_noise_fit_corrects_measurement_error():
    """Un bruit blanc ajouté écrase la pente naïve ; le variogramme corrigé la retrouve."""
    rng = np.random.default_rng(3)
    x = 0.3 * np.cumsum(S.fgn(20000, 0.15, rng)) + rng.normal(0, 0.4, 20000)
    fit = R.fit_variogram_noise(x, range(1, 21))
    assert fit["H_naive"] < 0.10
    assert abs(fit["H"] - 0.15) < 0.04
    assert abs(fit["eta2"] - 0.16) < 0.03


def test_simulated_ohlc_consistency():
    d = S.simulate_rfsv(50, 0.1, 0.3, 78, rng=np.random.default_rng(4))
    assert (d["high"] >= d[["open", "close"]].max(axis=1) - 1e-12).all()
    assert (d["low"] <= d[["open", "close"]].min(axis=1) + 1e-12).all()
    assert np.allclose(d["open"].values[1:], d["close"].values[:-1])


# ---------------------------------------------------------------- proxys
def test_parkinson_unbiased_constant_vol():
    """Volatilité constante, cotation quasi continue : Parkinson ≈ σ² (biais de
    discrétisation < 3 % avec 2 000 pas par séance)."""
    rng = np.random.default_rng(5)
    sig, m, n = 0.01, 2000, 3000
    paths = np.cumsum(rng.normal(0, sig / np.sqrt(m), (n, m)), axis=1)
    paths = np.hstack([np.zeros((n, 1)), paths])
    df = pd.DataFrame({"open": 1.0, "close": np.exp(paths[:, -1]),
                       "high": np.exp(paths.max(1)), "low": np.exp(paths.min(1))})
    for f in (V.parkinson, V.garman_klass):
        assert abs(f(df).mean() / sig ** 2 - 1) < 0.05


def test_log_vol_handles_zeros():
    v = pd.Series([0.0, 1e-4, 4e-4, -1e-5, 9e-4])
    lv = V.log_vol(v)
    assert np.isfinite(lv).all()


# ---------------------------------------------------------------- chargement
def test_parse_number_formats():
    assert DL.parse_number("12,345.67") == pytest.approx(12345.67)
    assert DL.parse_number("12.345,67") == pytest.approx(12345.67)
    assert DL.parse_number("12 345,67") == pytest.approx(12345.67)
    assert DL.parse_number("1 234,5") == pytest.approx(1234.5)
    assert DL.parse_number("-0,52%") == pytest.approx(-0.52)
    assert np.isnan(DL.parse_number("-"))


def test_read_investing_french(tmp_path):
    p = tmp_path / "masi.csv"
    p.write_text('"Date","Dernier","Ouv."," Plus Haut","Plus Bas","Vol.","Variation %"\n'
                 '"03/01/2024","12 150,30","12 100,00","12 200,10","12 050,00","","0,41%"\n'
                 '"02/01/2024","12 100,00","12 090,00","12 130,00","12 001,00","","-0,10%"\n',
                 encoding="utf-8")
    df = DL.read_ohlc(p)
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert df.index[0] == pd.Timestamp("2024-01-02")          # tri chronologique, jour en premier
    assert df.loc["2024-01-03", "close"] == pytest.approx(12150.30)


def test_read_investing_english(tmp_path):
    p = tmp_path / "egx.csv"
    p.write_text('Date,Price,Open,High,Low,Vol.,Change %\n'
                 '01/31/2024,"27,050.10","26,900.00","27,100.00","26,850.50",,0.5%\n'
                 '01/30/2024,"26,900.00","26,800.00","26,950.00","26,700.00",,0.1%\n')
    df = DL.read_ohlc(p)
    assert df.index[-1] == pd.Timestamp("2024-01-31")
    assert df["high"].iloc[-1] == pytest.approx(27100.0)


def test_clean_flags_flat_and_fixes_hl():
    idx = pd.bdate_range("2024-01-01", periods=4)
    df = pd.DataFrame({"open": [10, 10, 10.2, 10.2], "high": [10.1, 10.3, 10.2, 10.4],
                       "low": [9.9, 10.0, 10.2, 10.1], "close": [10.0, 10.25, 10.2, 10.35]}, index=idx)
    df.loc[idx[1], "high"] = 10.2                     # H < C : incohérent
    clean, log = DL.clean_ohlc(df)
    assert log["n_inconsistent_hl"] == 1
    assert clean.loc[idx[1], "high"] == pytest.approx(10.25)
    assert not clean.loc[idx[2], "valid_range"]       # séance plate


# ---------------------------------------------------------------- prévision
def test_rfsv_weights():
    w = F.rfsv_weights(0.1, 5)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(np.diff(w) < 0)                      # poids décroissants


def test_rfsv_forecast_constant_series():
    x = np.full(800, 2.0)
    f = F.rfsv_forecast(x, 0.1, 1)
    assert np.allclose(f[F.LOOKBACK:], 2.0)


def test_range_span_skips_unreliable_start():
    """Un début d'historique où H et L sont recopiés de O/C est écarté."""
    from src import simulation as S
    d = S.simulate_rfsv(1500, 0.1, 0.3, 78, rng=np.random.default_rng(6))
    d.index = pd.bdate_range("2010-01-01", periods=1500)
    d = d[["open", "high", "low", "close"]].copy()
    first = d.index[:400]
    d.loc[first, "high"] = d.loc[first, ["open", "close"]].max(axis=1)
    d.loc[first, "low"] = d.loc[first, ["open", "close"]].min(axis=1)
    clean, _ = DL.clean_ohlc(d)
    start = V.valid_range_span(clean)
    assert d.index[400] <= start <= d.index[700]
