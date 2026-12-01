"""Figure style for the embedding section.

Colours come from the palette in ``cosyne2027/style.py`` (the first three
slots stay distinguishable under colour-blind simulation). Populations get a
fixed colour everywhere. Ordered sweeps (r, M, noise, active share) use one
hue from light to dark.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"

INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8985"
RULE = "#d5dde4"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# One colour per population, the same in every figure.
POP = {
    "ideal": ORANGE,
    "grid": BLUE,
    "hpc": AQUA,
}

FONT_PT = 8
URW_DIR = Path("/usr/share/fonts/urw-base35")
GYRE_DIR = Path("/orcd/software/community/001/pkg/tex-live/20251104/"
                "texmf-dist/fonts/opentype/public/tex-gyre")


def ramp(color, n, lo=0.65, hi=0.0):
    """``n`` steps of one hue from light (mixed with white) to full."""
    r, g, b = mcolors.to_rgb(color)
    out = []
    for i in range(n):
        t = lo + (hi - lo) * (i / max(n - 1, 1))
        out.append((r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t))
    return out


def apply():
    # A Helvetica clone: Nimbus Sans where the node has it, otherwise TeX Gyre
    # Heros from TeX Live. With neither, matplotlib falls back to DejaVu Sans.
    family = "DejaVu Sans"
    for name, directory, pattern in (
            ("Nimbus Sans", URW_DIR, "NimbusSans-{}.otf"),
            ("TeX Gyre Heros", GYRE_DIR, "texgyreheros-{}.otf")):
        faces = ("Regular", "Bold", "Italic", "BoldItalic")
        if name == "TeX Gyre Heros":
            faces = tuple(s.lower() for s in faces)
        files = [directory / pattern.format(face) for face in faces]
        if all(f.exists() for f in files):
            for f in files:
                font_manager.fontManager.addfont(str(f))
            family = name
            break
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": [family, "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "mathtext.fallback": "stixsans",
        "font.size": FONT_PT,
        "axes.titlesize": FONT_PT,
        "axes.labelsize": FONT_PT,
        "legend.fontsize": FONT_PT - 1,
        "xtick.labelsize": FONT_PT - 1,
        "ytick.labelsize": FONT_PT - 1,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "text.color": INK,
        "lines.linewidth": 1.2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "figure.dpi": 150,
    })


def panel_label(ax, s, dx=-0.02, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=FONT_PT + 2,
            fontweight="bold", ha="right", va="bottom")


def save(fig, stem):
    FIGDIR.mkdir(exist_ok=True)
    fig.savefig(FIGDIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGDIR / f"{stem}.png", dpi=200, bbox_inches="tight",
                pad_inches=0.02)
