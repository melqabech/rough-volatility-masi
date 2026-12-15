"""Chargement et nettoyage des séries journalières OHLC.

Formats acceptés (détection automatique) :
- export Investing.com, en anglais (Date, Price, Open, High, Low, Vol., Change %)
  ou en français (Date, Dernier, Ouv., Plus Haut, Plus Bas, Vol., Variation %) ;
- export Bourse de Casablanca / Excel (Séance, Clôture, Ouverture, Plus haut, Plus bas) ;
- Yahoo Finance (Date, Open, High, Low, Close, Adj Close, Volume).
Les nombres « 12,345.67 », « 12.345,67 » et « 12 345,67 » sont tous reconnus.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

_ALIASES = {
    "date": ["date", "seance", "jour", "timestamp"],
    "close": ["close", "price", "dernier", "cloture", "clot", "valeur", "last", "adj close"],
    "open": ["open", "ouv", "ouverture"],
    "high": ["high", "plus haut", "haut", "max"],
    "low": ["low", "plus bas", "bas", "min"],
}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", "", s.lower()).strip()


def _match_columns(cols) -> dict:
    out = {}
    normed = {c: _norm(c) for c in cols}
    for key, aliases in _ALIASES.items():
        for alias in aliases:          # l'ordre des alias donne la priorité
            hit = [c for c, n in normed.items() if n == alias and c not in out.values()]
            if not hit:
                hit = [c for c, n in normed.items()
                       if n.startswith(alias) and c not in out.values()
                       and not (key == "close" and "adj" in n and alias != "adj close")]
            if hit:
                out[key] = hit[0]
                break
    return out


def parse_number(x) -> float:
    """Convertit un nombre au format anglo-saxon ou français en float."""
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().replace(" ", "").replace("\xa0", "").replace(" ", "")
    if s in ("", "-", "nan", "NaN", "None"):
        return np.nan
    s = re.sub(r"[^0-9,.\-eE]", "", s)
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):   # 12.345,67
            s = s.replace(".", "").replace(",", ".")
        else:                             # 12,345.67
            s = s.replace(",", "")
    elif "," in s:
        # 12345,67 (décimale) ou 12,345 (milliers) : une virgule suivie de 3 chiffres
        # exactement en fin de chaîne est ambiguë ; on la traite comme décimale si
        # elle est unique, sauf motif de milliers répété.
        if re.fullmatch(r"-?\d{1,3}(,\d{3}){2,}", s):
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    best, best_ok = None, -1
    for dayfirst in (True, False):
        d = pd.to_datetime(s, dayfirst=dayfirst, errors="coerce", format="mixed")
        ok = d.notna().sum()
        # en cas d'égalité, on préfère l'ordre qui donne des dates monotones
        mono = d.dropna().is_monotonic_increasing or d.dropna().is_monotonic_decreasing
        score = ok + (0.5 if mono else 0)
        if score > best_ok:
            best, best_ok = d, score
    return best


def read_ohlc(path: str | Path) -> pd.DataFrame:
    """Lit un fichier CSV/Excel et renvoie un DataFrame indexé par date
    avec les colonnes open, high, low, close (ordre chronologique)."""
    path = Path(path)
    if path.suffix.lower() in (".xls", ".xlsx"):
        raw = pd.read_excel(path)
    else:
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
        first = text.splitlines()[0]
        sep = max([",", ";", "\t"], key=first.count)
        raw = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig")
    cols = _match_columns(raw.columns)
    missing = {"date", "close"} - cols.keys()
    if missing:
        raise ValueError(f"{path.name}: colonnes introuvables {missing} parmi {list(raw.columns)}")
    df = pd.DataFrame({"date": _parse_dates(raw[cols["date"]])})
    for k in ("open", "high", "low", "close"):
        df[k] = raw[cols[k]].map(parse_number) if k in cols else np.nan
    df = df.dropna(subset=["date", "close"]).drop_duplicates("date")
    return df.set_index("date").sort_index()


def clean_ohlc(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Contrôles de qualité. Renvoie les données propres et un journal des corrections.

    - prix non positifs supprimés ;
    - plus haut / plus bas incohérents (H < max(O, C) ou L > min(O, C)) corrigés
      en les élargissant à O et C ;
    - séances « plates » (H = L) marquées : le range y est inutilisable
      (indice non calculé, jour férié recopié ou donnée manquante).
    """
    log = {"n_raw": int(len(df))}
    df = df.copy()
    df = df[(df["close"] > 0)]
    has_range = df[["open", "high", "low"]].notna().all(axis=1) & (df[["open", "high", "low"]] > 0).all(axis=1)
    oc_max, oc_min = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    # range réduit au corps de la bougie (H ≤ max(O,C) et L ≥ min(O,C)) : rare sur un
    # indice coté en continu (≈ 1-2 % des séances), systématique quand la source ne
    # renseigne pas réellement le plus haut / plus bas (H et L recopiés de O ou C).
    df["body_only"] = has_range & (df["high"] <= oc_max + 1e-9) & (df["low"] >= oc_min - 1e-9)
    log["share_body_only"] = float(df["body_only"][has_range].mean()) if has_range.any() else np.nan
    hi = df[["open", "close", "high"]].max(axis=1)
    lo = df[["open", "close", "low"]].min(axis=1)
    log["n_inconsistent_hl"] = int(((df["high"] < hi - 1e-9) | (df["low"] > lo + 1e-9))[has_range].sum())
    df.loc[has_range, "high"] = hi[has_range]
    df.loc[has_range, "low"] = lo[has_range]
    flat = has_range & (df["high"] <= df["low"])
    log["n_flat_range"] = int(flat.sum())
    df["valid_range"] = has_range & ~flat
    # séance répétée (clôture identique à la veille et range nul) : probablement non cotée
    stale = (df["close"].diff() == 0) & ~df["valid_range"]
    log["n_stale"] = int(stale.sum())
    df = df[~stale]
    log["n_clean"] = int(len(df))
    log["start"], log["end"] = str(df.index.min().date()), str(df.index.max().date())
    return df, log


def export_benchmark_data() -> None:
    """Écrit dans data/raw les séries de référence fournies par le paquet `arch`
    (copies d'exports Yahoo Finance, 1999-2018) : S&P 500, Nasdaq et VIX."""
    from arch.data import nasdaq, sp500, vix
    for name, mod in (("sp500.csv", sp500), ("nasdaq.csv", nasdaq)):
        p = C.DATA_RAW / name
        if not p.exists():
            d = mod.load()[["Open", "High", "Low", "Close"]]
            d.index.name = "Date"
            d.to_csv(p, float_format="%.4f")
    p = C.DATA_RAW / "vix.csv"
    if not p.exists():
        v = vix.load().rename(columns={"vix": "Close"})
        v.index.name = "Date"
        v.to_csv(p, float_format="%.4f")


def find_raw_file(filename: str) -> Path | None:
    """Cherche data/raw/<nom>.csv puis .xlsx / .xls."""
    stem = Path(filename).stem
    for ext in (".csv", ".xlsx", ".xls"):
        p = C.DATA_RAW / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def load_available_markets() -> dict:
    """Charge tous les marchés de config.MARKETS présents dans data/raw."""
    out = {}
    for key, (fname, label, group) in C.MARKETS.items():
        p = find_raw_file(fname)
        if p is None:
            continue
        df, log = clean_ohlc(read_ohlc(p))
        out[key] = {"data": df, "log": log, "label": label, "group": group, "file": p.name}
    return out
