"""style.py: one chart and print style for every notebook."""
import matplotlib.pyplot as plt
import pandas as pd

PALETTE = {"attributes": "#3B6EA8", "sentiment": "#4E9A6B", "combined": "#C07A2C", "baseline": "#8A8F98"}


def apply():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.figsize": (7, 4),
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    })
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
