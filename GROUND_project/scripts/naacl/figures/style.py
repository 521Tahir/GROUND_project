"""One visual system for every paper figure (dataviz skill: validated categorical palette in fixed
slot order, thin marks, recessive axes, direct labels, no dual axes). Import and call `use()`."""
import matplotlib as mpl
import matplotlib.pyplot as plt

# reference palette (validated, fixed order; first three slots are all-pairs safe)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
GROUND, BACKBONE, OTHER = SERIES[0], SERIES[1], SERIES[2]
SEQ = ["#dbe8f7", "#b8d1ef", "#8fb6e5", "#6397da", "#3f79cc", "#2a5fb0", "#1f468a"]   # one hue, light→dark
DIV_NEG, DIV_MID, DIV_POS = "#eb6834", "#d9d8d2", "#2a78d6"


def use():
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name, out=__import__("os").environ.get("FIG_OUT", "reports/figures/paper")):
    from pathlib import Path
    Path(out).mkdir(parents=True, exist_ok=True)
    try: fig.set_layout_engine("constrained")
    except Exception: pass
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/{name}.{ext}")
    plt.close(fig)
    return f"{out}/{name}.pdf"


def label_end(ax, x, y, text, color, dx=4):
    """Direct label at the end of a line (points), in ink colour with a coloured dot."""
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center", ha="left", fontsize=8, color=INK)
    ax.plot([x], [y], "o", color=color, ms=4.5, zorder=5)


def bar_value_labels(ax, bars, fmt="{:.1f}", dy=2):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, dy), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=INK2)
