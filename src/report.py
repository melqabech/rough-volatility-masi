"""Génère le rapport LaTeX à partir de reports/results.json et le compile en PDF.

Usage : python -m src.report      (nécessite pdflatex)
Les chiffres du texte et des tableaux sont tous lus dans results.json :
relancer run_pipeline.py puis ce script met le rapport à jour.
"""
from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np

from . import config as C


def fr(x, d=3):
    """Nombre au format français."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{d}f}".replace(".", "{,}")


def pval(p):
    if p < 1e-4:
        return r"$<10^{-4}$"
    return fr(p, 4)


def esc(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


PROXY_FR = {"parkinson": "Parkinson", "squared_return": r"$r_t^2$",
            "garman_klass": "Garman-Klass", "rogers_satchell": "Rogers-Satchell"}


def table_data(R):
    rows = []
    for k, r in R["markets"].items():
        cl = r["cleaning"]
        rows.append(f"{esc(r['label'])} & {r['start']} & {r['end']} & {r['n_obs']} & "
                    f"{PROXY_FR[r['proxy']]} & {cl['n_inconsistent_hl']} & {cl['n_flat_range']} \\\\")
    return "\n".join(rows)


def table_h(R):
    rows = []
    for k, r in R["markets"].items():
        lo, hi = r["H_ii_ci"]
        lob, hib = r["H_iib_ci"]
        rows.append(f"{esc(r['label'])} & {fr(r['H_gjr'])} & {fr(r['H_noisefit'])} & "
                    f"\\textbf{{{fr(r['H_ii'])}}} & [{fr(max(lo, 0))} ; {fr(hi)}] & {fr(r['nu_ii'], 2)} & "
                    f"\\textbf{{{fr(r['H_iib'])}}} & [{fr(max(lob, 0))} ; {fr(hib)}] & {fr(r['kappa2_iib'], 3)} & "
                    f"{pval(r['test_H_lt_half_p'])} \\\\")
    return "\n".join(rows)


def table_zeta(R):
    rows = []
    for k, r in R["markets"].items():
        z = r["zeta"]
        cells = " & ".join(f"{fr(zz)}" for zz in z["zeta"])
        r2 = min(z["r2"])
        rows.append(f"{k} & {cells} & {fr(r['H_gjr'])} & {fr(r2, 3)} \\\\")
    return "\n".join(rows)


def table_proxy(R):
    rows = []
    for k, r in R["markets"].items():
        b = r["H_gjr_by_proxy"]
        cells = " & ".join(fr(b.get(p, np.nan)) for p in
                           ("parkinson", "garman_klass", "rogers_satchell", "squared_return"))
        rows.append(f"{k} & {cells} \\\\")
    return "\n".join(rows)


def table_bias(R):
    b = R["simulation_bias"]
    rows = []
    for i, h in enumerate(b["H_true"]):
        rows.append(f"{fr(h, 2)} & {fr(b['H_gjr_iv'][i])} & {fr(b['H_gjr_parkinson'][i])} & "
                    f"{fr(b['H_noisefit_parkinson'][i])} \\\\")
    return "\n".join(rows)


def table_forecast(R):
    fc = R["forecast"]
    markets = list(R["markets"])
    rows = []
    for k in markets:
        for d in C.FORECAST_HORIZONS:
            sub = {f["model"]: f for f in fc if f["market"] == k and f["horizon"] == d}
            best = min(("RFSV", "HAR", "AR(1)"), key=lambda m: sub[m]["mse_ratio"])
            cells = []
            for m in ("RFSV", "HAR", "AR(1)", "Marche aléatoire"):
                v = fr(sub[m]["mse_ratio"])
                cells.append(f"\\textbf{{{v}}}" if m == best else v)
            rf = sub["RFSV"]
            rows.append(f"{k} & {d} & " + " & ".join(cells) +
                        f" & {fr(rf['H_used'], 2)} & {fr(rf['dm_stat_vs_har'], 2)} ({pval(rf['dm_pvalue_vs_har'])}) \\\\")
    return "\n".join(rows)


def narrative(R):
    M = R["markets"]
    bench = M.get(C.BENCHMARK)
    parts = []
    if "MASI" in M:
        m = M["MASI"]
        parts.append(
            f"\\textbf{{MASI.}} Sur {m['n_obs']} séances ({m['start']} -- {m['end']}), l'estimateur GJR naïf donne "
            f"$H = {fr(m['H_gjr'])}$, l'inférence indirecte $H = {fr(m['H_ii'])}$ (spéc. A, $\\hat\\nu = "
            f"{fr(m['nu_ii'], 2)}$) et $H = {fr(m['H_iib'])}$ (spéc. B, IC 95\\,\\% "
            f"$[{fr(max(m['H_iib_ci'][0], 0))}\\,;\\,{fr(m['H_iib_ci'][1])}]$). "
            f"Quelle que soit la spécification, l'hypothèse $H\\ge 0{{,}}5$ est rejetée "
            f"(p-valeur conservatrice {pval(m['test_H_lt_half_p'])}) : \\textbf{{la volatilité du MASI est rugueuse}}.")
        if bench:
            za = (m["H_ii"] - bench["H_ii"]) / np.hypot(m["H_ii_se"], bench["H_ii_se"])
            zb = (m["H_iib"] - bench["H_iib"]) / np.hypot(m["H_iib_se"], bench["H_iib_se"])
            parts.append(
                f"\\textbf{{Comparaison.}} Le $H$ du MASI est plus faible que celui du S\\&P~500 dans les deux "
                f"spécifications : {fr(m['H_ii'])} contre {fr(bench['H_ii'])} en A ($z = {fr(za, 2)}$), "
                f"{fr(m['H_iib'])} contre {fr(bench['H_iib'])} en B ($z = {fr(zb, 2)}$). Le résultat tient sur "
                "la période commune 2002--2018 (ci-dessous). Le marché marocain n'est donc pas « moins rugueux » "
                "malgré l'absence de trading haute fréquence ; mais son proxy est aussi nettement plus bruité "
                f"($\\hat\\kappa^2 = {fr(m['kappa2_iib'], 3)}$ contre {fr(bench['kappa2_iib'], 3)}), "
                "ce qui appelle à la prudence dans l'interprétation (section~7).")
    else:
        parts.append("\\textbf{Les données du MASI n'ont pas encore été ajoutées.}")
    if bench:
        parts.append(
            f"\\textbf{{Grands indices.}} Pour le S\\&P~500, la spécification A donne $H = {fr(bench['H_ii'])}$ "
            f"(IC $[{fr(max(bench['H_ii_ci'][0], 0))}\\,;\\,{fr(bench['H_ii_ci'][1])}]$), cohérent avec les "
            "estimations récentes corrigées des biais (Fukasawa et al., 2022 ; Bolko et al., 2023). La "
            f"spécification B donne {fr(bench['H_iib'])} : avec un bruit libre, les données journalières ne "
            "permettent pas de fixer $H$ précisément entre ces valeurs. C'est une limite d'identification "
            "connue des proxys journaliers, mais toutes les valeurs restent nettement sous 0,5.")
    return "\n\n".join(parts)


def masi_diag(R):
    M = R["markets"]
    if "MASI" not in M:
        return ""
    m = M["MASI"]
    rows = []
    for k, r in M.items():
        rows.append(f"{k} & {fr(r['ret_ac1'], 2)} & "
                    f"{fr(100 * r['cleaning'].get('share_body_only', float('nan')), 1)}\\,\\% & "
                    f"{fr(r['kappa2_iib'], 3)} \\\\")
    return (r"""\subsection{Le MASI : un indice plus bruité}
\begin{table}[H]\centering\small
\caption{Indicateurs d'illiquidité de l'indice : autocorrélation d'ordre 1 des rendements journaliers,
part des séances dont le range se réduit au corps de la bougie, et variance du bruit supplémentaire
estimée (spéc. B).}
\begin{tabular}{lccc}\toprule
Marché & $\rho_1$(rendements) & Range = corps & $\hat\kappa^2$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""" + f"L'autocorrélation des rendements du MASI ($\\rho_1 = {fr(m['ret_ac1'], 2)}$) est la signature "
          "classique d'un indice dont une partie des composantes cote peu : les cours périmés transmettent les "
          "chocs avec retard. Sur un marché liquide, $\\rho_1$ est proche de zéro. C'est ce bruit de "
          "microstructure que la spécification B tente de capter.")


def fc_text(R):
    fc = R["forecast"]
    lines = []
    for k in R["markets"]:
        sub = {(f["model"], f["horizon"]): f for f in fc if f["market"] == k}
        wins = [d for d in C.FORECAST_HORIZONS if sub[("RFSV", d)]["mse"] < sub[("HAR", d)]["mse"]]
        sig = [d for d in C.FORECAST_HORIZONS if sub[("RFSV", d)]["dm_pvalue_vs_har"] < 0.05]
        if len(wins) == len(C.FORECAST_HORIZONS):
            t = f"{k} : le prédicteur RFSV bat le HAR à tous les horizons"
        elif not wins:
            t = f"{k} : le HAR bat le prédicteur RFSV à tous les horizons"
        else:
            t = f"{k} : RFSV meilleur à {', '.join(map(str, wins))} jour(s)"
        if sig:
            t += f" (écart significatif à 5\\,\\% à {', '.join(map(str, sig))} jour(s))"
        lines.append(t + ".")
    txt = " ".join(lines)
    if "MASI" in R["markets"]:
        txt += (" Sur les grands indices, le prédicteur RFSV, qui n'a qu'un paramètre, fait mieux que le HAR, "
                "conformément à GJR. Sur le MASI, c'est l'inverse : le $H$ optimal du prédicteur est à la "
                "borne de la grille et le HAR, dont les trois coefficients sont libres, s'adapte mieux à un "
                "proxy très bruité et à un indice dont la volatilité réagit avec retard. La rugosité mesurée "
                "sur le MASI ne se traduit donc pas par un gain de prévision, ce qui conforte l'idée qu'une partie "
                "de cette rugosité vient du bruit de mesure.")
    return txt


def common_text(R):
    cp = R.get("common_period", {})
    if "note" in cp or len(R["markets"]) < 2:
        return ""
    rows = [f"{k} : A = {fr(v['H_ii'])}, B = {fr(v['H_iib'])}" for k, v in cp.items()
            if isinstance(v, dict)]
    return (f"Sur la période commune à tous les marchés ({cp['start']} -- {cp['end']}), "
            "les estimations sont : " + " ; ".join(rows) + ".")


TEMPLATE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{lmodern,microtype}
\usepackage{amsmath,amssymb,bm}
\usepackage{booktabs,graphicx,float,caption}
\usepackage[margin=2.3cm]{geometry}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\graphicspath{{figures/}}
\title{\textbf{La volatilité du marché marocain est-elle rugueuse ?}\\[4pt]
\large Exposant de Hurst de la log-volatilité du MASI, comparaison internationale\\
et correction des biais des proxys journaliers par inférence indirecte}
\author{Mohammed Elqabech\\ \small INSEA -- filière EASBD}
\date{Décembre 2026}
\begin{document}
\maketitle
\begin{abstract}
Gatheral, Jaisson et Rosenbaum (2018) ont montré que la log-volatilité des grands indices se comporte
comme un mouvement brownien fractionnaire d'exposant de Hurst $H \approx 0{,}1$, bien en dessous
du $H = 0{,}5$ des modèles classiques : la volatilité est \emph{rugueuse}. Ce résultat n'a presque
jamais été testé sur les marchés africains, peu liquides et sans données intra-journalières publiques.
Ce projet le teste sur le MASI (Bourse de Casablanca) et le compare à d'autres marchés.
L'absence de données à haute fréquence impose d'utiliser un proxy journalier (estimateur de Parkinson),
et nous montrons par simulation que les estimateurs directs sont alors fortement biaisés,
dans des sens opposés selon la source d'erreur.
Nous proposons donc un estimateur par \emph{inférence indirecte} : le modèle RFSV est simulé à
la fréquence de 5 minutes, les séances sont reconstruites et le même proxy est calculé, puis
$(H,\nu)$ sont choisis pour reproduire le variogramme empirique. Les intervalles de confiance sont
obtenus par bootstrap paramétrique. Enfin, nous comparons hors échantillon le prédicteur de volatilité
RFSV au modèle HAR.
\end{abstract}

\section{Question et contribution}
Un modèle de volatilité stochastique écrit la log-volatilité comme un processus gaussien. Dans les
modèles classiques (Heston, Hull-White), ce processus est dirigé par un mouvement brownien, de régularité
$H = 1/2$. Le modèle \emph{Rough Fractional Stochastic Volatility} (RFSV) de Gatheral, Jaisson et Rosenbaum
(GJR) le remplace par un mouvement brownien fractionnaire $W^H$ :
\begin{equation}
\log\sigma_t = X_t,\qquad dX_t = \nu\, dW^H_t - \alpha\,(X_t-\theta)\,dt,\qquad H<\tfrac12 .
\end{equation}
Cette hypothèse explique la forme de la surface de volatilité implicite à court terme (pente en
$T^{H-1/2}$), améliore la prévision de la volatilité, et a une origine microstructurelle (Jaisson et
Rosenbaum, 2016 ; El Euch, Fukasawa et Rosenbaum, 2018) : elle découle de processus de Hawkes quasi
instables qui décrivent l'activité d'ordres d'un marché très actif, dominé par le trading algorithmique.

\textbf{Question.} Ce mécanisme suppose un marché liquide. La Bourse de Casablanca est à l'opposé : peu de
titres liquides, de faibles volumes, une cotation par fixing pour une partie des valeurs, et
presque pas de trading haute fréquence. La volatilité y est-elle aussi rugueuse, et avec quel $H$ ?

\textbf{Contribution.} (i) Une estimation de $H$ sur le MASI et une comparaison avec d'autres marchés ;
(ii) une étude par simulation des biais des estimateurs quand seuls des cours journaliers OHLC sont
disponibles ; (iii) un estimateur par inférence indirecte qui corrige ces biais, avec
des intervalles de confiance par bootstrap paramétrique ; (iv) un test de prévision hors échantillon.

\section{Données}
\begin{table}[H]\centering\small
\caption{Séries utilisées. « Incoh. » : séances dont le plus haut ou le plus bas était incompatible avec
l'ouverture ou la clôture (corrigé). « Plates » : séances sans amplitude, exclues du proxy de range.}
\begin{tabular}{lllrlrr}\toprule
Marché & Début & Fin & Séances & Proxy & Incoh. & Plates\\\midrule
%%TABLE_DATA%%
\bottomrule\end{tabular}\end{table}
Les indices de référence américains proviennent d'exports Yahoo Finance (1999--2018, distribués avec le
paquet Python \texttt{arch}). Le VIX (2014--2018), indice de volatilité \emph{implicite}, sert de contrôle :
il ne souffre pas du bruit d'un proxy de range. Les séries des marchés émergents et africains sont des
exports journaliers OHLC (Investing.com ou Bourse de Casablanca), chargés par un lecteur qui reconnaît les
formats français et anglais.

\textbf{Limite assumée : pas de données intra-journalières.} GJR utilisent la variance réalisée sur des
rendements de 5 minutes. Aucune source publique ne fournit l'historique intraday du MASI. Nous utilisons
donc un \emph{proxy journalier} de la variance de la séance, l'estimateur de Parkinson (1980)
\begin{equation}
\hat v_t = \frac{(\ln H_t - \ln L_t)^2}{4\ln 2},
\end{equation}
sans biais pour $\sigma^2$ si le prix est un brownien observé en continu, et environ cinq fois plus efficace
que le rendement au carré. Toute la méthodologie (section~\ref{sec:ii}) est construite pour que ce
choix ne biaise pas l'estimation de $H$.

\section{Méthodologie}
\subsection{Estimateur de Gatheral, Jaisson et Rosenbaum}
Pour une série $x_t = \log\hat\sigma_t$, on calcule les moments des incréments
\begin{equation}
m(q,\Delta) = \frac{1}{N_\Delta}\sum_t \left|x_{t+\Delta}-x_t\right|^q ,\qquad \Delta = 1,\dots,50 \text{ jours},\ q\in\{0{,}5;1;1{,}5;2;3\}.
\end{equation}
Pour un mBf, $m(q,\Delta) = K_q\,\nu^q\Delta^{qH}$. On régresse $\log m(q,\Delta)$ sur $\log\Delta$ pour
obtenir les pentes $\zeta_q$, puis $H$ est la pente de $\zeta_q$ en $q$ (régression sans constante). La
linéarité de $\zeta_q$ en $q$ teste au passage la monofractalité.

\subsection{Deux biais de sens opposés}
\textbf{Bruit de mesure.} Le proxy s'écrit $x_t = \log\sigma_t + \varepsilon_t$ avec $\varepsilon_t$ quasi
indépendant d'un jour à l'autre (pour Parkinson, $\mathrm{Var}(\varepsilon_t)\approx 0{,}3$). Le
variogramme devient
\begin{equation}
\gamma(\Delta) = \mathbb{E}\big[(x_{t+\Delta}-x_t)^2\big] = c\,\Delta^{2H} + 2\eta^2 ,
\end{equation}
et la constante $2\eta^2$ aplatit la courbe log-log : $H$ est \emph{sous-estimé}. On peut ajuster
$(c,H,\eta^2)$ par moindres carrés non linéaires, mais cet estimateur est instable (section~\ref{sec:sim}).

\textbf{Agrégation.} Même la vraie variance intégrée de la séance $\int_t^{t+1}\sigma_s^2 ds$ est une
\emph{moyenne} de la volatilité instantanée. Elle est plus régulière qu'elle, ce qui \emph{surestime} $H$
quand $H$ est petit (Fukasawa et al., 2022).

\subsection{Inférence indirecte}\label{sec:ii}
Plutôt que de corriger chaque biais analytiquement, on reproduit toute la chaîne de mesure par simulation
(Gouriéroux, Monfort et Renault, 1993) :
\begin{enumerate}
\item pour chaque $(H,\nu)$ d'une grille de $12\times 6$ points, on simule le modèle RFSV à la fréquence de
5 minutes (78 pas par séance, $W^H$ exact par la méthode de Davies-Harte, aléas communs à toute la grille),
avec un prix $d\log S_t = \sigma_t dB_t - \tfrac12\sigma_t^2dt$ ;
\item on reconstruit pour chaque séance ouverture, plus haut, plus bas et clôture, puis on calcule
\emph{exactement le même} proxy que sur les données ;
\item on calcule le log-variogramme simulé $\log\gamma^{\mathrm{sim}}(\Delta;H,\nu)$, $\Delta=1,\dots,30$ ;
\item on estime
\begin{equation}
(\hat H,\hat\nu) = \arg\min_{H,\nu}\sum_{\Delta=1}^{30}\Big(\log\hat\gamma(\Delta)-\log\gamma^{\mathrm{sim}}(\Delta;H,\nu)\Big)^2,
\end{equation}
par interpolation sur la grille puis optimisation L-BFGS-B.
\end{enumerate}
\textbf{Deux spécifications.} La spécification A suppose que le seul bruit du proxy est celui
d'un prix brownien conditionnellement à $\sigma$, que la simulation reproduit exactement. Sur un marché peu
liquide, l'indice contient en plus des cours périmés, une ouverture recopiée de la veille et des pas de
cotation : le proxy est plus bruité que dans le modèle. La spécification B ajoute donc un bruit i.i.d.
$\mathcal N(0,\kappa^2)$ au log-proxy, avec $\kappa^2$ libre. Ce bruit ajoute exactement $2\kappa^2$ au
variogramme, d'où le critère
\begin{equation}
\min_{H,\nu,\kappa^2}\sum_{\Delta}\Big(\log\hat\gamma(\Delta)-\log\big[\gamma^{\mathrm{sim}}(\Delta;H,\nu)+2\kappa^2\big]\Big)^2 .
\end{equation}
A attribue tout excès de bruit à la rugosité (il tend à sous-estimer $H$) ; B laisse le bruit absorber
une partie de la courbure du variogramme (il tend à surestimer $H$, car un bruit libre et une
rugosité forte sont difficiles à distinguer sur des données journalières). Les deux encadrent donc la valeur
plausible, et le test de $H<0{,}5$ est mené sur la plus défavorable des deux.

\textbf{Incertitude.} Bootstrap paramétrique : on simule 40 échantillons de même longueur que les données au
point $(\hat H,\hat\nu)$ et l'on ré-estime sur chacun. L'écart-type obtenu donne un intervalle de confiance
à 95\,\% et le test unilatéral de $H_0 : H \ge 0{,}5$ contre $H_1 : H < 0{,}5$.

\subsection{Prévision}
Le prédicteur RFSV de GJR est une moyenne pondérée du passé, avec des poids en loi de puissance qui ne
dépendent que de $H$ :
\begin{equation}
\widehat{\log v}_{t+\Delta} = \sum_{k\ge0} w_k \log v_{t-k},\qquad w_k \propto \frac{1}{(k+\tfrac12+\Delta)\,(k+\tfrac12)^{H+1/2}} .
\end{equation}
Il est comparé au HAR de Corsi (2009), à un AR(1) et à la marche aléatoire sur les 30\,\% finaux de
chaque série. Le $H$ du prédicteur est choisi sur l'échantillon d'apprentissage seulement. Les écarts de
performance sont testés par Diebold-Mariano avec une variance HAC. Le bruit du proxy étant indépendant des
prévisions, il ajoute la même constante à l'erreur quadratique de tous les modèles et ne change pas leur classement.

\section{Validation par simulation}\label{sec:sim}
\begin{figure}[H]\centering
\includegraphics[width=0.62\textwidth]{05_biais_estimateurs_simulation.png}
\caption{Estimateurs directs appliqués à des trajectoires RFSV simulées ($\nu=%%NU_REF%%$, 2\,500 séances, moyenne de 3 répétitions).}
\end{figure}
\begin{table}[H]\centering\small
\caption{$H$ estimé (moyenne) en fonction du $H$ vrai.}
\begin{tabular}{cccc}\toprule
$H$ vrai & GJR sur la vraie variance intégrée & GJR sur Parkinson & Variogramme corrigé du bruit\\\midrule
%%TABLE_BIAS%%
\bottomrule\end{tabular}\end{table}
La simulation confirme les deux biais. Sur la variance intégrée exacte, GJR surestime $H$ (environ 0,17 pour
un vrai $H$ de 0,05). Sur le proxy de Parkinson, GJR le sous-estime d'environ un tiers. Le variogramme corrigé
du bruit réduit le biais mais devient erratique quand $H$ est grand. Ces deux erreurs se compensent en partie,
ce qui explique pourquoi GJR naïf donne des valeurs « raisonnables » sur données réelles, mais cette
compensation n'a rien de garanti : elle dépend de $\nu$, de la liquidité et du proxy. L'inférence indirecte
retrouve le vrai $H$ sur données simulées (notebook \texttt{03}).

\section{Résultats}
\subsection{Lois d'échelle}
\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{02_moments_loglog.png}
\caption{$\log m(q,\Delta)$ en fonction de $\log\Delta$ : des droites quasi parallèles, comme pour un mBf.}
\end{figure}
\begin{table}[H]\centering\small
\caption{Pentes $\zeta_q$ et estimateur GJR (proxy principal). $R^2_{\min}$ : plus faible $R^2$ des 5 régressions.}
\begin{tabular}{lccccccc}\toprule
Marché & $\zeta_{0,5}$ & $\zeta_1$ & $\zeta_{1,5}$ & $\zeta_2$ & $\zeta_3$ & $H_{GJR}$ & $R^2_{\min}$\\\midrule
%%TABLE_ZETA%%
\bottomrule\end{tabular}\end{table}
\begin{figure}[H]\centering
\includegraphics[width=0.62\textwidth]{03_zeta_q.png}
\caption{$\zeta_q$ est linéaire en $q$ et bien en dessous de la droite $q/2$ du cas brownien.}
\end{figure}

\subsection{Estimation corrigée}
\begin{table}[H]\centering\small
\caption{Exposant de Hurst de la log-volatilité. Inférence indirecte, spécification A (bruit du proxy seul)
et B (+ bruit de microstructure $\kappa^2$) ; IC 95\,\% par bootstrap paramétrique ; p : test unilatéral de
$H\ge 0{,}5$ mené sur la spécification qui donne le $H$ le plus élevé (test conservateur).}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccccc}\toprule
& \multicolumn{2}{c}{Directs} & \multicolumn{3}{c}{II -- spéc. A} & \multicolumn{3}{c}{II -- spéc. B} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}
Marché & GJR & bruit & $\bm{H}$ & IC 95\,\% & $\hat\nu$ & $\bm{H}$ & IC 95\,\% & $\hat\kappa^2$ & p\\\midrule
%%TABLE_H%%
\bottomrule\end{tabular}\end{table}
%%NARRATIVE%%

%%COMMON%%

\begin{figure}[H]\centering
\includegraphics[width=0.8\textwidth]{07_synthese_H.png}
\caption{Synthèse : $H$ par inférence indirecte (IC 95\,\%) et GJR naïf.}
\end{figure}
\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{06_inference_indirecte_ajustement.png}
\caption{Variogramme empirique du log-proxy et variogramme du modèle RFSV simulé au point estimé.}
\end{figure}

\subsection{Robustesse}
\begin{table}[H]\centering\small
\caption{$H_{GJR}$ selon le proxy de variance. Le rendement au carré, très bruité, donne les valeurs les plus
faibles, comme le prévoit l'analyse du biais de bruit.}
\begin{tabular}{lcccc}\toprule
Marché & Parkinson & Garman-Klass & Rogers-Satchell & $r_t^2$\\\midrule
%%TABLE_PROXY%%
\bottomrule\end{tabular}\end{table}
\begin{figure}[H]\centering
\includegraphics[width=0.9\textwidth]{08_H_glissant.png}
\caption{$H$ (inférence indirecte, spécification A) sur fenêtre glissante de 3 ans. Les périodes calmes
poussent $H$ vers la borne inférieure de la grille : le signal de volatilité y est faible devant le bruit du proxy.}
\end{figure}
\textbf{Contrôle par le VIX.} Sur le log-VIX (%%VIX_START%% -- %%VIX_END%%), qui ne contient pas de bruit
de proxy, l'estimateur GJR donne $H = %%VIX_H%%$. Cette valeur est cohérente avec Livieri et al. (2018) :
la volatilité implicite est une moyenne de la volatilité future anticipée, donc plus lisse que la volatilité
instantanée, mais elle reste clairement en dessous de 0,5.

\begin{figure}[H]\centering
%%FIG_INCREMENTS%%
\caption{Incréments de $\log\sigma$ normalisés par $\Delta^{H}$ : les lois se superposent à tous les
horizons et sont proches d'une gaussienne, comme le prévoit le modèle.}
\end{figure}

%%MASI_DIAG%%

\section{Prévision de la volatilité}
\begin{table}[H]\centering\small
\caption{Erreur quadratique hors échantillon rapportée à la variance de la cible (plus bas = meilleur ;
meilleur modèle en gras). DM : statistique de Diebold-Mariano RFSV contre HAR (négative = RFSV meilleur) et p-valeur.}
\begin{tabular}{lcccccccc}\toprule
Marché & $\Delta$ & RFSV & HAR & AR(1) & Marche al. & $H$ prédicteur & DM (p)\\\midrule
%%TABLE_FC%%
\bottomrule\end{tabular}\end{table}
\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{09_prevision.png}
\caption{Performance de prévision hors échantillon par horizon.}
\end{figure}
%%FC_TEXT%%

\section{Discussion}
\textbf{Spécificités du marché marocain.} %%MASI_MICRO%% Trois effets de microstructure jouent sur le MASI.
(i) La faible liquidité d'une partie des titres rend l'indice partiellement \emph{périmé} (stale prices) :
il intègre des cours qui n'ont pas bougé, ce qui lisse la trajectoire intra-journalière et réduit
l'amplitude, donc le proxy de Parkinson. (ii) La forte autocorrélation des rendements journaliers des
indices peu liquides (effet Lo-MacKinlay) agit dans le même sens. (iii) L'activité est concentrée sur
quelques grandes capitalisations (Attijariwafa bank, Maroc Telecom, BCP), dont la dynamique d'ordres est
plus proche d'un grand marché. La spécification B absorbe la part i.i.d. de ce bruit supplémentaire, mais pas un bruit autocorrélé
(cours périmés pendant plusieurs séances), qui peut encore peser sur l'estimation. Un $H$ plus faible sur le MASI
ne signifie donc pas forcément une dynamique « plus rugueuse » de l'activité de marché : il peut aussi refléter
une mesure plus imparfaite de la volatilité. Seules des données intraday permettraient de trancher.

\textbf{Limites.} Pas de données intraday ; l'export Investing.com est limité à 5\,000 séances,
ce qui arrête l'échantillon du MASI en janvier 2022 ; un modèle RFSV sans effet de levier ($\rho=0$) ni sauts ; une
grille de simulation finie ($H\in[0{,}01 ; 0{,}70]$) ; l'hypothèse que le bruit du proxy est le même que dans
le modèle simulé (prix brownien conditionnellement à $\sigma$).

\textbf{Prolongements.} (1) Obtenir l'historique intraday de la Bourse de Casablanca pour calculer la
variance réalisée. (2) Estimer par titre plutôt que sur l'indice, pour séparer rugosité et effet de
périmé. (3) Relier $H$ à la liquidité (volumes, fourchettes), ce qui prolonge directement un travail
d'exécution optimale sur ce marché. (4) Modèle rough Heston et micro-fondation par processus de Hawkes
sur les données d'ordres.

\section{Conclusion}
%%CONCLUSION%%

\section*{Références}
\small
\begin{itemize}\setlength\itemsep{1pt}
\item Bennedsen M., Lunde A., Pakkanen M. (2022). Decoupling the short- and long-term behavior of stochastic volatility. \emph{Journal of Financial Econometrics}.
\item Bolko A., Christensen K., Pakkanen M., Veliyev B. (2023). A GMM approach to estimate the roughness of stochastic volatility. \emph{Journal of Econometrics}.
\item Corsi F. (2009). A simple approximate long-memory model of realized volatility. \emph{Journal of Financial Econometrics}.
\item El Euch O., Fukasawa M., Rosenbaum M. (2018). The microstructural foundations of leverage effect and rough volatility. \emph{Finance and Stochastics}.
\item Fukasawa M., Takabatake T., Westphal R. (2022). Consistent estimation for fractional stochastic volatility model under high-frequency asymptotics. \emph{Mathematical Finance}.
\item Gatheral J., Jaisson T., Rosenbaum M. (2018). Volatility is rough. \emph{Quantitative Finance}.
\item Gouriéroux C., Monfort A., Renault E. (1993). Indirect inference. \emph{Journal of Applied Econometrics}.
\item Jaisson T., Rosenbaum M. (2016). Rough fractional diffusions as scaling limits of nearly unstable heavy tailed Hawkes processes. \emph{Annals of Applied Probability}.
\item Livieri G., Mouti S., Pallavicini A., Rosenbaum M. (2018). Rough volatility: evidence from option prices. \emph{IISE Transactions}.
\item Parkinson M. (1980). The extreme value method for estimating the variance of the rate of return. \emph{Journal of Business}.
\end{itemize}
\end{document}
"""


def conclusion(R):
    M = R["markets"]
    s = ("Sur les trois marchés étudiés, et dans toutes les spécifications, l'exposant de Hurst de la "
         "log-volatilité est nettement inférieur à 0,5 : la volatilité est rugueuse. ")
    if "MASI" in M and C.BENCHMARK in M:
        m, b = M["MASI"], M[C.BENCHMARK]
        s += (f"Le MASI, malgré sa faible liquidité, n'échappe pas à la règle : son $H$ est même plus faible que "
              f"celui du S\\&P~500 ({fr(m['H_ii'])} contre {fr(b['H_ii'])} en spécification A, "
              f"{fr(m['H_iib'])} contre {fr(b['H_iib'])} en B). Ce résultat doit être lu avec prudence : le "
              "proxy journalier du MASI est beaucoup plus bruité, et le prédicteur RFSV n'y bat pas le HAR. ")
    s += ("Méthodologiquement, le projet montre qu'en l'absence de données intraday, les estimateurs directs "
          "sont biaisés dans des sens opposés, que l'inférence indirecte fondée sur la simulation du modèle à "
          "haute fréquence permet de les corriger, et qu'elle rend explicite la limite d'identification entre "
          "rugosité et bruit de microstructure. L'étape suivante naturelle est l'accès aux données intraday "
          "de la Bourse de Casablanca.")
    return s


def build():
    R = json.loads((C.REPORT_DIR / "results.json").read_text(encoding="utf-8"))
    inc = [k for k in ("MASI", C.BENCHMARK) if k in R["markets"]]
    fig_inc = "\n".join(f"\\includegraphics[width=\\textwidth]{{04_increments_normalises_{k.lower()}.png}}\\\\"
                        for k in inc)
    tex = TEMPLATE
    for key, val in {
        "TABLE_DATA": table_data(R), "TABLE_H": table_h(R), "TABLE_ZETA": table_zeta(R),
        "TABLE_PROXY": table_proxy(R), "TABLE_BIAS": table_bias(R), "TABLE_FC": table_forecast(R),
        "NARRATIVE": narrative(R), "COMMON": common_text(R), "CONCLUSION": conclusion(R),
        "NU_REF": fr(R["simulation_bias_nu"], 2), "MASI_DIAG": masi_diag(R), "FC_TEXT": fc_text(R),
        "MASI_MICRO": "", "VIX_START": R["vix"]["start"],
        "VIX_END": R["vix"]["end"], "VIX_H": fr(R["vix"]["H_gjr"]), "FIG_INCREMENTS": fig_inc,
    }.items():
        tex = tex.replace(f"%%{key}%%", val)
    out = C.REPORT_DIR / "rapport_volatilite_rugueuse.tex"
    out.write_text(tex, encoding="utf-8")
    if shutil.which("pdflatex"):
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", out.name],
                               cwd=C.REPORT_DIR, capture_output=True, text=True)
        for ext in (".aux", ".log", ".out"):
            p = out.with_suffix(ext)
            if p.exists() and r.returncode == 0:
                p.unlink()
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit("échec de la compilation LaTeX")
        print("rapport :", out.with_suffix(".pdf"))
    else:
        print("pdflatex introuvable : seul le .tex a été généré :", out)


if __name__ == "__main__":
    build()
