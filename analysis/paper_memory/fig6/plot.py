"""Drawing Figure 6's panels B to F (panel A is a schematic drawn by hand).

Each ``draw_*`` takes an axes and a ``data.Panel`` and draws only what the
panel's rows hold; an empty panel says so in the axes. The same functions
draw the per-panel figures and the assembled one.

Fonts. The PDFs name the PDF core font Helvetica and embed nothing, so
Illustrator opens them with its own Helvetica and the text stays live
(``pdf.use14corefonts``). Core fonts encode Latin-1 only, so labels are
plain text: "xi" for the encoded state, no mathtext anywhere (log axes get
plain tick labels, since matplotlib's default log labels are mathtext). The
PNG previews render with Nimbus Sans, URW's metric clone of Helvetica.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

from .data import FIXED_LAGS, K10PASS, SCHEDULES, TRAIN_N, Panel  # noqa: E402
from .registry import AFTER_FIND, ARM_STYLE, FIRST_EPISODE, INK, LABEL_TEXT  # noqa: E402

INK_2 = "#52514e"
INK_MUTED = "#8a8985"
FONT_PT = 7
URW_DIR = Path("/usr/share/fonts/urw-base35")


def apply_style() -> None:
    for face in ("Regular", "Bold", "Italic", "BoldItalic"):
        f = URW_DIR / f"NimbusSans-{face}.otf"
        if f.exists():
            font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update({
        "pdf.use14corefonts": True,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Nimbus Sans"],
        "font.size": FONT_PT,
        "axes.titlesize": FONT_PT,
        "axes.labelsize": FONT_PT,
        "legend.fontsize": FONT_PT - 1,
        "xtick.labelsize": FONT_PT - 1,
        "ytick.labelsize": FONT_PT - 1,
        "axes.unicode_minus": False,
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
        "text.color": INK,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
    })
    if "text.parse_math" in mpl.rcParams:
        mpl.rcParams["text.parse_math"] = False


def _linestyle(arm: str):
    return ARM_STYLE.get(arm, ARM_STYLE["noxi"])["linestyle"]


def _marker_kw(row, size: float = 4.0) -> dict:
    fill = row["fill"]
    kw = {"marker": row["marker"], "markersize": size, "markeredgecolor": row["color"],
          "markeredgewidth": 0.8}
    if fill == "none":
        kw["markerfacecolor"] = "white"
    elif fill == "left":
        kw.update(fillstyle="left", markerfacecolor=row["color"],
                  markerfacecoloralt="white")
    else:
        kw["markerfacecolor"] = row["color"]
    return kw


def _empty(ax, text: str = "no runs yet") -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
            color=INK_MUTED)


def _unit_axis(ax, which: str = "y") -> None:
    getattr(ax, f"set_{which}lim")(-0.02, 1.02)
    getattr(ax, f"set_{which}ticks")([0, 0.5, 1])


def _se(v) -> float:
    return 0.0 if v is None or pd.isna(v) else float(v)


def draw_a(ax) -> None:
    """Panel A's slot: the schematic is drawn by hand."""
    ax.set_axis_off()
    ax.text(0.5, 0.5, "A: schematic\n(drawn by hand)", transform=ax.transAxes,
            ha="center", va="center", color=INK_MUTED)


def draw_b(ax, p: Panel, legend: bool = True) -> list:
    """P against ACC, y = x, error bars on both axes, the best in-weights
    agent ringed. Returns legend handles."""
    ax.plot([0, 1], [0, 1], color=INK_MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_xlabel(f"Plasticity P ({TRAIN_N if p.name == 'B' else p.name[1:]} arenas)")
    ax.set_ylabel("Final success ACC")
    _unit_axis(ax, "x")
    _unit_axis(ax, "y")
    ax.set_aspect("equal")
    if p.rows.empty:
        _empty(ax)
        return []
    for row in p.rows.to_dict("records"):
        ax.errorbar(row["P"], row["ACC"], xerr=_se(row["P_se"]), yerr=_se(row["ACC_se"]),
                    color=row["color"], elinewidth=0.5, capsize=0, ls="none",
                    zorder=3 if row["family"] != "iw" else 2, **_marker_kw(row))
        if row.get("best_iw"):
            ax.plot(row["P"], row["ACC"], marker="o", ms=9, mfc="none", mec=INK,
                    mew=0.7, zorder=4)
    handles = []
    seen = set()
    modes = set()
    for row in p.rows.to_dict("records"):
        name = row["model"]
        if row.get("labels") == LABEL_TEXT[AFTER_FIND]:
            name += ", labels after find"
        if row.get("labels"):
            modes.add(row["labels"])
        if name in seen:
            continue
        seen.add(name)
        kw = _marker_kw({**row, "fill": "full"})
        handles.append(Line2D([], [], ls="none", label=name, **kw))
    if modes == {LABEL_TEXT[FIRST_EPISODE]}:
        handles.append(Line2D([], [], ls="none", label="in-weights: labels from the first "
                              "episode"))
    handles += [Line2D([], [], ls="none", marker="o", ms=4, mfc=INK_2, mec=INK_2,
                       label="filled: view only"),
                Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=INK_2,
                       label="open: with xi"),
                Line2D([], [], ls="none", marker="s", ms=4, mfc=INK_2, mec=INK_2,
                       label="square: given arena ID"),
                Line2D([], [], ls="none", marker="o", ms=9, mfc="none", mec=INK,
                       mew=0.7, label="best in-weights agent")]
    if legend:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  ncol=1, handletextpad=0.3, labelspacing=0.3, borderaxespad=0)
    return handles


def _lines(ax, rows: pd.DataFrame, x: str, y: str = "success", ms: float = 3.0) -> None:
    for key, g in rows.groupby("key", sort=False):
        g = g.sort_values(x)
        r = g.iloc[0].to_dict()
        ax.errorbar(g[x], g[y], yerr=g[f"{y}_se"].fillna(0.0), color=r["color"],
                    ls=_linestyle(r["arm"]), lw=1.0, elinewidth=0.5, capsize=0,
                    label=r["label"], **_marker_kw(r, ms))


def main_legend_handles(rows: pd.DataFrame) -> list:
    """One handle per model and arm of the main panels, in a fixed order.
    The oracle-label mode, shared by the in-weights rows, is one note line
    at the end rather than part of each entry (the after-find mode, once it
    has runs, stays in its entries' names)."""
    out, seen, modes = [], set(), set()
    for r in rows.to_dict("records"):
        if r["key"] in seen:
            continue
        seen.add(r["key"])
        label = r["label"]
        mode = r.get("labels") or ""
        if mode == LABEL_TEXT[FIRST_EPISODE] and label.endswith(f", {mode}"):
            label = label[:-len(f", {mode}")]
            modes.add(mode)
        out.append(Line2D([], [], color=r["color"], ls=_linestyle(r["arm"]), lw=1.0,
                          label=label, **_marker_kw(r, 3.0)))
    if modes:
        out.append(Line2D([], [], ls="none", label="in-weights: labels from the first episode"))
    return out


def draw_c(ax, p: Panel) -> None:
    ax.set_xscale("log")
    ax.set_xlim(8, 250)
    ax.xaxis.set_major_locator(FixedLocator([10, 50, 100, 200]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Episodes per arena")
    ax.set_ylabel(f"Final success, {TRAIN_N} arenas")
    _unit_axis(ax)
    if p.rows.empty:
        _empty(ax)
        return
    _lines(ax, p.rows, "episodes_per_arena", "ACC")


TICK_KW = {"marker": "|", "markersize": 9, "markeredgewidth": 1.4, "ls": "none",
           "zorder": 6}


def draw_d(ax, p: Panel) -> None:
    """Success against N; each model's training N (the shared 10, or the N
    its curriculum reached if lower) as a short tick on its own line."""
    ax.set_xlim(0.5, 30.5)
    ax.set_xticks([1, 10, 20, 30])
    ax.set_xlabel("Arenas N")
    ax.set_ylabel("Success")
    _unit_axis(ax)
    if p.rows.empty:
        _empty(ax)
        return
    _lines(ax, p.rows, "N", ms=2.0)
    for key, t in (p.extra.get("training_n") or {}).items():
        g = p.rows[(p.rows["key"] == key) & (p.rows["N"] == t.get("N"))]
        if len(g):
            ax.plot(g["N"], g["success"], color=g["color"].iloc[0], **TICK_KW)


def tick_handle() -> Line2D:
    return Line2D([], [], color=INK, label="tick: training N (the curriculum's, if lower)",
                  **TICK_KW)


def draw_e(ax, p: Panel, iax=None) -> None:
    """The forgetting curve on ``ax``; the in-context agent's one-variable
    tests as bars on ``iax``, a narrow axes beside it (none: no bars)."""
    top = p.extra.get("max_since", FIXED_LAGS)
    ax.set_xlim(-0.5, top + 0.5)
    ax.set_xticks([0, 5, 10, 15, 20] if top == FIXED_LAGS else [0, 10, 20, top])
    ax.set_xlabel("Arenas learned since" + (" (first 10 arenas)" if top == FIXED_LAGS
                                            else " (every arena)"))
    ax.set_ylabel("Success on the arena")
    _unit_axis(ax)
    if p.rows.empty:
        _empty(ax)
    else:
        _lines(ax, p.rows, "since", ms=2.0)
    if iax is not None:
        draw_e_inset(iax, p.extra.get("inset"))


def draw_e_inset(iax, ins: pd.DataFrame | None) -> None:
    """Two bars per in-context arm: long stays at N = 10 and more arenas at
    training-like stays; a dotted line on each marks the training condition
    (k10pass at N = 10)."""
    iax.set_ylim(0, 1)
    iax.set_yticks([0, 0.5, 1])
    iax.tick_params(labelsize=FONT_PT - 2, length=1.5)
    iax.set_title("in-context:\none variable", fontsize=FONT_PT - 1, pad=3)
    if ins is None or ins.empty:
        iax.set_xticks([])
        _empty(iax, "no runs")
        return
    bars = ins[~ins["reference"]]
    tests = list(dict.fromkeys(bars["test"]))
    keys = list(dict.fromkeys(ins["key"]))
    width = 0.8 / max(len(keys), 1)
    for i, key in enumerate(keys):
        g = bars[bars["key"] == key]
        r = ins[ins["key"] == key].iloc[0].to_dict()
        xs = [tests.index(t) + (i - (len(keys) - 1) / 2) * width for t in g["test"]]
        face = r["color"] if r["fill"] == "full" else "white"
        iax.bar(xs, g["ACC"], width=width * 0.9, color=face, edgecolor=r["color"],
                linewidth=0.7, yerr=g["ACC_se"].fillna(0.0),
                error_kw={"elinewidth": 0.5, "capsize": 0, "ecolor": INK_2})
        ref = ins[(ins["key"] == key) & ins["reference"]]
        if len(ref):
            for x in xs:
                iax.plot([x - width / 2, x + width / 2], [ref["ACC"].iloc[0]] * 2,
                         color=INK, lw=0.8, ls=(0, (1, 1)))
    iax.set_xlim(-0.6, len(tests) - 0.4)
    iax.set_xticks(range(len(tests)))
    short = {"long stays, N = 10": "long\nstays", "more arenas, N = 30": "30\narenas"}
    iax.set_xticklabels([short.get(t, t) for t in tests], fontsize=FONT_PT - 3)
    iax.set_xlabel(f"dotted: {K10PASS},\nN = {TRAIN_N}", fontsize=FONT_PT - 2, color=INK_2)


def _steps_label(v, _pos=None) -> str:
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e3:
        return f"{v / 1e3:g}k"
    return f"{v:g}"


def draw_f(ax, p: Panel) -> None:
    ax.set_xscale("log")
    ax.set_xlim(5e5, 2.5e8)
    ax.xaxis.set_major_locator(FixedLocator([1e6, 4e6, 16e6, 64e6, 160e6]))
    ax.xaxis.set_major_formatter(FuncFormatter(_steps_label))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel(f"Final success, {TRAIN_N} arenas")
    _unit_axis(ax)
    budget, cap = p.extra.get("agenthash_steps"), p.extra.get("cap_steps")
    for x, text in ((budget, "Agent-HaSH's steps"), (cap, "10x cap")):
        if x:
            ax.axvline(x, color=INK_MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
            ax.text(x, 0.6, f"{text} ", color=INK_2, ha="right", va="center",
                    rotation=90, fontsize=FONT_PT - 2, transform=ax.get_xaxis_transform())
    if p.rows.empty:
        _empty(ax)
        return
    _lines(ax, p.rows, "env_steps", "ACC", ms=2.5)


def _letter(ax, letter: str) -> None:
    ax.text(-0.28, 1.08, letter, transform=ax.transAxes, fontsize=FONT_PT + 2,
            fontweight="bold", ha="left", va="bottom")


DRAW = {"B": draw_b, "C": draw_c, "D": draw_d, "E": draw_e, "F": draw_f}


def save(fig, stem: Path) -> list[Path]:
    out = []
    for ext, dpi in (("pdf", None), ("png", 300)):
        f = stem.with_suffix(f".{ext}")
        fig.savefig(f, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        out.append(f)
    plt.close(fig)
    return out


def panel_figure(p: Panel, stem: Path, legend_rows: pd.DataFrame | None = None) -> list[Path]:
    """One panel on its own, with its legend beside it."""
    apply_style()
    kind = p.name[0]
    if kind == "E" and "inset" in p.extra:
        fig = plt.figure(figsize=(3.3, 2.1))
        gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.35)
        ax = fig.add_subplot(gs[0, 0])
        side = fig.add_subplot(gs[0, 1])
        draw_e(ax, p, side)
    else:
        fig, ax = plt.subplots(figsize=(2.4, 2.1))
        DRAW[kind](ax, p)
        side = ax
    if kind != "B" and legend_rows is not None and not legend_rows.empty:
        handles = main_legend_handles(legend_rows)
        if p.extra.get("training_n"):
            handles.append(tick_handle())
        side.legend(handles=handles, loc="upper left",
                  bbox_to_anchor=(1.02, 1.0), borderaxespad=0, handlelength=2.2,
                  labelspacing=0.3)
    return save(fig, stem)


def assembled_figure(panels: dict[str, Panel], stem: Path, title: str = "") -> list[Path]:
    """Panels A to F on a 2 x 3 grid with the main models' legend below."""
    apply_style()
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.62], hspace=0.62, wspace=0.55)
    ge = gs[1, 1].subgridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.45)
    axes = {"A": fig.add_subplot(gs[0, 0]), "B": fig.add_subplot(gs[0, 1]),
            "C": fig.add_subplot(gs[0, 2]), "D": fig.add_subplot(gs[1, 0]),
            "E": fig.add_subplot(ge[0, 0]), "F": fig.add_subplot(gs[1, 2])}
    draw_a(axes["A"])
    handles_b = draw_b(axes["B"], panels["B"], legend=False)
    for k in "CDF":
        DRAW[k](axes[k], panels[k])
    draw_e(axes["E"], panels["E"], fig.add_subplot(ge[0, 1]))
    for k, ax in axes.items():
        _letter(ax, k)
    gl = gs[2, :].subgridspec(1, 2, width_ratios=[1.0, 1.7], wspace=0.05)
    main_rows = pd.concat([panels[k].rows for k in "CDEF" if not panels[k].rows.empty]
                          or [pd.DataFrame(columns=["key"])])
    main = main_legend_handles(main_rows) if len(main_rows) else []
    if main and panels["D"].extra.get("training_n"):
        main.append(tick_handle())
    lax = fig.add_subplot(gl[0, 0])
    lax.set_axis_off()
    if main:
        lax.legend(handles=main, loc="upper left", ncol=1, handlelength=2.2,
                   columnspacing=1.0, labelspacing=0.3, title="Panels C to F",
                   title_fontsize=FONT_PT - 1, borderaxespad=0)
    bax = fig.add_subplot(gl[0, 1])
    bax.set_axis_off()
    if handles_b:
        bax.legend(handles=handles_b, loc="upper left", ncol=4, fontsize=FONT_PT - 2,
                   handletextpad=0.2, columnspacing=0.8, labelspacing=0.25,
                   title="Panel B", title_fontsize=FONT_PT - 1, borderaxespad=0)
    if title:
        fig.suptitle(title, fontsize=FONT_PT, color=INK_2, y=0.995)
    return save(fig, stem)



# One hue, light to dark, for episodes per arena (a magnitude).
SCHEDULE_RAMP = {10: "#a8c8ef", 50: "#6aa3e6", 100: "#257de0", 200: "#143f73"}


def fading_figure(p: Panel, stem: Path) -> list[Path]:
    """S5's fading against overwriting: one small panel per main model and
    arm, one line per schedule (light to dark: 10 to 200 episodes per
    arena), success on an arena against arenas learned since, within 10
    arenas."""
    apply_style()
    keys = [k for k in p.extra.get("main_keys", [])
            if len(p.rows) and k in set(p.rows["key"])]
    if not keys:
        fig, ax = plt.subplots(figsize=(2.4, 2.1))
        _empty(ax)
        return save(fig, stem)
    ncol = min(3, len(keys))
    nrow = -(-len(keys) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 1.9 * nrow), squeeze=False)
    for ax in axs.flat[len(keys):]:
        ax.set_axis_off()
    for ax, key in zip(axs.flat, keys):
        g = p.rows[p.rows["key"] == key]
        ax.set_title(g["label"].iloc[0], fontsize=FONT_PT)
        for S in SCHEDULES:
            h = g[g["schedule"] == S].sort_values("since")
            if len(h):
                ax.errorbar(h["since"], h["success"], yerr=h["success_se"].fillna(0.0),
                            color=SCHEDULE_RAMP[S], lw=1.0, elinewidth=0.5, capsize=0,
                            marker="o", ms=2.0, label=f"{S} per arena")
        ax.set_xlim(-0.5, TRAIN_N - 0.5)
        ax.set_xticks([0, 3, 6, 9])
        ax.set_xlabel("Arenas learned since")
        ax.set_ylabel("Success on the arena")
        _unit_axis(ax)
    handles = [Line2D([], [], color=SCHEDULE_RAMP[S], lw=1.0, marker="o", ms=2.0,
                      label=f"{S} episodes per arena") for S in SCHEDULES]
    fig.legend(handles=handles, loc="upper center", ncol=len(SCHEDULES),
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, stem)
