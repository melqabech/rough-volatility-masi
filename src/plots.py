"""Style graphique commun (traits fins, grille discrète, texte en encre neutre)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": C.TEXT_2, "axes.labelcolor": C.TEXT, "text.color": C.TEXT,
        "xtick.color": C.TEXT_2, "ytick.color": C.TEXT_2,
        "axes.grid": True, "grid.color": C.GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "legend.frameon": False,
    })


def color(key: str) -> str:
    return C.COLORS.get(key, C.TEXT_2)


def save(fig, name: str):
    fig.savefig(C.FIG_DIR / f"{name}.png")
    plt.close(fig)
