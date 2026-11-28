"""Figures (all text in English: titles, axis labels, legends, annotations and file names).

Every function takes tables produced by analysis.py / robustness.py and writes one PNG to outputs/figures/.
Colours: Okabe-Ito colour-blind-safe palette; identity is never carried by colour alone (markers, labels, direct
annotations are used as well).
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import config as C
from .analysis import DESIGN_LABEL, EFFECT_PAIRS, VIEWS
from .common import ensure_dir

DESIGN_COLOR = {1: "#7F7F7F", 2: "#56B4E9", 3: "#0072B2", 4: "#E69F00", 5: "#D55E00", 6: "#CC79A7"}
FAMILY_COLOR = {"DL": "#0072B2", "ML": "#E69F00", "Structural": "#009E73"}
PAIR_COLOR = {"4 vs 2": "#E69F00", "5 vs 3": "#D55E00", "5 vs 4": "#0072B2", "3 vs 2": "#56B4E9", "5 vs 2": "#009E73",
              "2 vs 1": "#7F7F7F"}
PAIR_MARKER = {"4 vs 2": "o", "5 vs 3": "s", "5 vs 4": "D", "3 vs 2": "^", "5 vs 2": "v", "2 vs 1": "P"}
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "axes.edgecolor": "#999999",
                     "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.labelcolor": INK, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220,
                     "axes.spines.top": False, "axes.spines.right": False})

LABEL = {m: C.MODEL_LABEL[m] for m in C.MODEL_LABEL}


def fig_dir() -> str:
    return ensure_dir(os.path.join(C.OUT_DIR, "figures"))


def _save(fig, name: str) -> str:
    """Stamp the footer under the lowest drawn element, then save with a tight bounding box."""
    _stamp(fig)
    path = os.path.join(fig_dir(), name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    return path


def _note(fig, text: str):
    """Register the footer note; it is drawn by _save so that it can never overlap the axes or tick labels."""
    fig._ta_note = text or ""


def _stamp(fig):
    lines = []
    note = getattr(fig, "_ta_note", "")
    if note:
        lines.append((note, MUTED))
    if C.SYNTHETIC or C.QUICK:
        tag = []
        if C.SYNTHETIC:
            tag.append("SYNTHETIC DATA")
        if C.QUICK:
            tag.append("QUICK MODE")
        lines.append((" | ".join(tag) + " - code test, not results", "#B00020"))
    if not lines:
        return
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    fw, fh = fig.get_size_inches()
    y = (bb.y0 - 0.10) / fh
    for text, color in lines:
        t = fig.text(bb.x0 / fw, y, text, ha="left", va="top", fontsize=7.6, color=color)
        y -= 0.19 / fh


# ---------------------------------------------------------------------------------------------
# 1. Information timeline
# ---------------------------------------------------------------------------------------------
def fig_information_timeline() -> str:
    fig, ax = plt.subplots(figsize=(11.0, 4.9))
    ax.set_xlim(7.2, 34.2)
    ax.set_ylim(-3.2, 4.3)
    ax.axis("off")
    ax.hlines(0, 8, 33.0, color="#444444", lw=1.6, zorder=2)
    # day bands under the tick labels
    ax.add_patch(plt.Rectangle((8, -1.2), 16, 0.34, fc="#F1F1F1", ec="none", zorder=0))
    ax.add_patch(plt.Rectangle((24, -1.2), 9, 0.34, fc="#E4E4E4", ec="none", zorder=0))
    ax.text(16, -1.03, "day d", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.text(27.0, -1.03, "day d+1", ha="center", va="center", fontsize=8.5, color=MUTED)
    for t in range(8, 33, 2):
        ax.vlines(t, -0.1, 0.1, color="#444444", lw=1, zorder=2)
        ax.text(t, -0.42, f"{t % 24:02d}:00", ha="center", va="top", fontsize=8, color=MUTED,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    # stop lines cross the axis; labels sit under the day bands
    for x, label, c in ((8.75, "W1 stop\nfirst update + 30 min", "#56B4E9"), (30.0, "W2 stop\n06:00 on the next working day", "#D55E00")):
        ax.vlines(x, -1.35, 0.55, color=c, lw=2.6, zorder=3)
        ax.text(x, -1.5, label, ha="center", va="top", fontsize=8.6, color=INK, fontweight="bold")
    events = [(8.25, "Antam first update\nday d (about 08:15)", 1.0, "#222222", "left"),
              (16.0, "IHSG close\n16:00", 1.0, "#009E73", "right"),
              (16.25, "JISDOR\n16:15", 2.25, "#009E73", "center"),
              (17.0, "BI rate\n17:00", 1.0, "#009E73", "left"),
              (28.5, "US close: S&P 500, DXY, VIX, UST yields,\nGC, GLD (04:00-05:00 WIB)", 1.0, "#0072B2", "right"),
              (32.25, "Antam first update day d+1\n= target of h = 1", 2.25, "#222222", "right")]
    for x, label, y, c, ha in events:
        ax.plot([x], [0], marker="o", color=c, ms=6.5, zorder=5)
        ax.vlines(x, 0, y - 0.08, color=c, lw=0.9, zorder=2)
        dx = {"left": 0.12, "right": -0.12, "center": 0.0}[ha]
        ax.text(x + dx, y, label, ha=ha, va="bottom", fontsize=8.3, color=INK)
    ax.annotate("", xy=(30.0, 3.65), xytext=(8.75, 3.65), arrowprops=dict(arrowstyle="<->", color="#999999", lw=0.9))
    ax.text(19.4, 3.75, "information born between the two stops: the afternoon closes and the US close", ha="center",
            va="bottom", fontsize=8.4, color=MUTED)
    ax.text(8.0, -3.05, "A value is usable by a design only if its birth time + 30 min <= the design's stop time; the latest-born value is used.",
            fontsize=8.3, color=MUTED, ha="left")
    ax.set_title("When information is born, and where the two designs stop collecting it (times in WIB)", loc="left")
    _note(fig, "")
    return _save(fig, "fig01_information_timeline.png")


# ---------------------------------------------------------------------------------------------
# 2. Effect versus horizon
# ---------------------------------------------------------------------------------------------
def fig_effect_vs_horizon(summ: pd.DataFrame) -> str:
    hs = sorted(summ["horizon"].unique())
    xpos = {h: i for i, h in enumerate(hs)}
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for a, b, label in EFFECT_PAIRS:
        pn = f"{a} vs {b}"
        g = summ[summ.pair == pn].sort_values("horizon")
        x = [xpos[h] for h in g["horizon"]]
        c = PAIR_COLOR[pn]
        ax.fill_between(x, g["median_ci_low"], g["median_ci_high"], color=c, alpha=0.13, lw=0)
        ax.plot(x, g["median_mse_ratio"], color=c, marker=PAIR_MARKER[pn], ms=5.5, lw=1.6, label=f"{pn}: {label}")
    ax.axhline(1.0, color="#444444", lw=1)
    if 1 in xpos:
        ax.hlines([C.RQ_TIME_MEDIAN, C.RQ_CONTENT_MEDIAN], xpos[1] - 0.25, xpos[1] + 0.25, color=MUTED, lw=1.2, ls="--")
        ax.text(xpos[1] + 0.3, C.RQ_TIME_MEDIAN, f"{C.RQ_TIME_MEDIAN:.2f} (time)", fontsize=7.5, va="center", color=MUTED)
        ax.text(xpos[1] + 0.3, C.RQ_CONTENT_MEDIAN, f"{C.RQ_CONTENT_MEDIAN:.2f} (content)", fontsize=7.5, va="center", color=MUTED)
    n_ind = summ.drop_duplicates("horizon").set_index("horizon")["independent_obs"]
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"h = {h}\n(~{n_ind[h]:.0f} indep. obs.)" for h in hs], fontsize=8)
    ax.set_ylabel("Median MSE ratio across 21 models (< 1 = richer design is better)")
    ax.set_title("Time and content effects by forecast horizon (shaded: 95% block-bootstrap interval)", loc="left")
    ax.legend(fontsize=7.8, loc="best")
    _note(fig, "Decisions use h = 1 only; longer horizons are descriptive (few independent observations).")
    return _save(fig, "fig02_effect_vs_horizon.png")


# ---------------------------------------------------------------------------------------------
# 3. Ratio by model
# ---------------------------------------------------------------------------------------------
def fig_ratio_by_model(eff: pd.DataFrame, h: int = 1) -> str:
    pairs = ["4 vs 2", "5 vs 3", "5 vs 4"]
    order = C.DL_MODELS + C.ML_MODELS
    fig, ax = plt.subplots(figsize=(7.4, 8.6))
    fig.subplots_adjust(left=0.19, right=0.97, top=0.955, bottom=0.17)
    ypos = {m: i + (0.6 if m in C.ML_MODELS else 0.0) for i, m in enumerate(order)}
    offs = {"4 vs 2": -0.24, "5 vs 3": 0.0, "5 vs 4": 0.24}
    for pn in pairs:
        g = eff[(eff.pair == pn) & (eff.horizon == h)].set_index("model")
        for m in order:
            r = g.loc[m]
            y = ypos[m] + offs[pn]
            c = PAIR_COLOR[pn]
            ax.plot([r.ratio_ci_low, r.ratio_ci_high], [y, y], color=c, lw=1.1, alpha=0.9)
            ax.plot(r.mse_ratio, y, marker=PAIR_MARKER[pn], ms=5, color=c, mfc=c if r.dm_bh_reject else "white", mew=1.1)
    ax.axvline(1.0, color="#444444", lw=1)
    ax.axvline(C.RQ_TIME_MEDIAN, color=MUTED, lw=0.9, ls=":")
    ax.axvline(C.RQ_CONTENT_MEDIAN, color=MUTED, lw=0.9, ls=":")
    ax.set_yticks([ypos[m] for m in order])
    ax.set_yticklabels([LABEL[m] for m in order], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("MSE ratio (log scale; < 1 = the first design of the pair is better)")
    ax.axhspan(-0.7, len(C.DL_MODELS) - 0.3, color="#EAF2FA", zorder=0, lw=0)
    ax.text(ax.get_xlim()[1], 0.1, "DL ", ha="right", va="center", fontsize=8, color=MUTED)
    ax.text(ax.get_xlim()[1], len(C.DL_MODELS) + 0.8, "ML ", ha="right", va="center", fontsize=8, color=MUTED)
    ph = [Line2D([0], [0], color=PAIR_COLOR[p], marker=PAIR_MARKER[p], lw=1.1, ms=5, label=p) for p in pairs]
    bh_f = Line2D([0], [0], color=MUTED, marker="o", mfc=MUTED, lw=0, ms=5, label="filled: passes BH (q = 0.05)")
    bh_o = Line2D([0], [0], color=MUTED, marker="o", mfc="white", lw=0, ms=5, label="open: does not pass BH")
    handles = [ph[0], bh_f, ph[1], bh_o, ph[2]]      # column-major fill -> row 1: three pairs, row 2: BH markers
    ax.set_xticks([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.085), ncol=3, fontsize=7.8, columnspacing=2.2)
    n_ind = eff[(eff.horizon == h)]["independent_obs"].iloc[0]
    ax.set_title(f"MSE ratio by model, h = {h} (95% block-bootstrap interval; ~{n_ind:.0f} independent observations)", loc="left")
    _note(fig, "Dotted lines: 0.95 (time rule) and 0.90 (content rule).")
    return _save(fig, f"fig03_ratio_by_model_h{h}.png")


# ---------------------------------------------------------------------------------------------
# 4. Variance shares
# ---------------------------------------------------------------------------------------------
def fig_variance_shares(vs: pd.DataFrame) -> str:
    hs = sorted(vs["horizon"].unique())
    sources = list(vs["source"].unique())
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    h_color = {h: c for h, c in zip(hs, ["#0072B2", "#D55E00", "#009E73", "#E69F00"])}
    for j, h in enumerate(hs):
        for i, s in enumerate(sources):
            r = vs[(vs.horizon == h) & (vs.source == s)].iloc[0]
            y = i + (j - (len(hs) - 1) / 2) * 0.28
            ax.barh(y, r.share, height=0.24, color=h_color[h], alpha=0.85)
            ax.plot([r.ci_low, r.ci_high], [y, y], color="#222222", lw=1.2)
            ax.text(max(r.ci_high, r.share) + 0.012, y, f"{100 * r.share:.0f}%", va="center", fontsize=8)
    ax.set_yticks(range(len(sources)))
    ax.set_yticklabels([s.replace(" (", "\n(") for s in sources], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Share of the variation in log MSE (105 cells = 5 designs x 21 models)")
    ax.legend(handles=[Patch(color=h_color[h], label=f"h = {h}") for h in hs], loc="lower right")
    ax.set_title("What explains accuracy: design (time and content) or model? (two-way ANOVA, 95% block-bootstrap interval)", loc="left", fontsize=9.5)
    _note(fig, "Design 1 (history only) is included as the reference point.")
    return _save(fig, "fig04_variance_shares.png")


# ---------------------------------------------------------------------------------------------
# 5. MSE heat map relative to design 2
# ---------------------------------------------------------------------------------------------
def fig_mse_heatmap(metrics: pd.DataFrame, h: int = 1) -> str:
    order = C.DL_MODELS + C.ML_MODELS
    sub = metrics[(metrics.horizon == h) & (metrics.design.isin(C.MAIN_DESIGNS)) & (metrics.model != C.STRUCTURAL)]
    P = sub.pivot(index="design", columns="model", values="mse_return").loc[C.MAIN_DESIGNS, order]
    rel = P / P.loc[2]
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    im = ax.imshow(np.log2(rel.to_numpy()), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([LABEL[m] for m in order], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(5))
    ax.set_yticklabels([f"{d}: {DESIGN_LABEL[d]}" for d in C.MAIN_DESIGNS], fontsize=8.5)
    ax.grid(False)
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            v = rel.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8, color="white" if abs(np.log2(v)) > 1.6 else INK)
    ax.axvline(len(C.DL_MODELS) - 0.5, color="white", lw=3)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.set_ticklabels(["0.25", "0.5", "1", "2", "4"])
    cb.set_label("MSE relative to design 2 (same model)")
    ax.set_title(f"Test MSE of the return by design and model, relative to design 2 (W1/I1), h = {h}  (blue = more accurate)", loc="left")
    _note(fig, "Left block: deep learning (11 models); right block: machine learning (10 models).")
    return _save(fig, f"fig05_mse_heatmap_h{h}.png")


# ---------------------------------------------------------------------------------------------
# 6. Rankings in three views with MCS
# ---------------------------------------------------------------------------------------------
def fig_rank_views(rk: pd.DataFrame, mcs: pd.DataFrame, h: int = 1) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 6.4), gridspec_kw={"width_ratios": [21, 11, 10]})
    for ax, (view, models) in zip(axes, VIEWS.items()):
        order = list(models)
        R = rk[(rk.view == view) & (rk.horizon == h)].pivot(index="model", columns="design", values="rank_mse_return").loc[order, C.MAIN_DESIGNS]
        M = mcs[(mcs.view == view) & (mcs.horizon == h)].pivot(index="model", columns="design", values="in_mcs").loc[order, C.MAIN_DESIGNS]
        ax.imshow(R.to_numpy(), cmap="Blues_r", vmin=1, vmax=len(order) * 1.15, aspect="auto")
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                inside = bool(M.iloc[i, j])
                ax.text(j, i, f"{R.iloc[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if R.iloc[i, j] < len(order) * 0.45 else INK, fontweight="bold" if inside else "normal")
                if inside:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#D55E00", lw=1.6))
        ax.set_xticks(range(5))
        ax.set_xticklabels([f"D{d}\n{DESIGN_LABEL[d]}" for d in C.MAIN_DESIGNS], fontsize=7.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([LABEL[m] for m in order] if ax is axes[0] else [LABEL[m] for m in order], fontsize=8)
        ax.grid(False)
        n_models = len(order)
        ax.set_title({"pooled": f"Pooled (21 models)", "DL": "Deep learning only (11)", "ML": "Machine learning only (10)"}[view], fontsize=9.5)
    axes[0].set_ylabel("Models")
    fig.suptitle(f"Rank by MSE of the return at h = {h} (1 = best). Orange frame and bold = inside the 90% Model Confidence Set of that view", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    _note(fig, "Ranks are descriptive; read them together with the Model Confidence Set.")
    return _save(fig, f"fig06_rank_views_h{h}.png")


# ---------------------------------------------------------------------------------------------
# 7. Rank change 4 -> 5
# ---------------------------------------------------------------------------------------------
def fig_rank_change(rc: pd.DataFrame, h: int = 1) -> str:
    g = rc[(rc.horizon == h) & (rc.view == "pooled")].copy()
    fig, ax = plt.subplots(figsize=(6.6, 7.2))
    for r in g.itertuples():
        c = FAMILY_COLOR[C.FAMILY[r.model]]
        ax.plot([0, 1], [r.rank_design4, r.rank_design5], color=c, lw=1.5, marker="o", ms=4, alpha=0.9)
        ax.text(-0.04, r.rank_design4, f"{LABEL[r.model]}", ha="right", va="center", fontsize=7.8)
        ax.text(1.04, r.rank_design5, f"{LABEL[r.model]}", ha="left", va="center", fontsize=7.8)
    ax.set_xlim(-0.7, 1.7)
    ax.set_ylim(len(g) + 0.8, 0.2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Design 4 (W2, macro only)", "Design 5 (W2, macro + gold)"])
    ax.set_ylabel("Pooled rank by MSE of the return (1 = best)")
    ax.grid(False)
    ax.spines["left"].set_visible(True)
    sp = g["spearman_rank4_vs_rank5"].iloc[0]
    ax.set_yticks([1, 5, 10, 15, 20])
    ax.legend(handles=[Line2D([0], [0], color=FAMILY_COLOR[f], lw=2, label=f) for f in ("DL", "ML")], loc="upper center",
              bbox_to_anchor=(0.5, -0.075), ncol=2)
    ax.set_title(f"Does adding world gold change the ranking? h = {h}  (Spearman correlation of ranks = {sp:.2f})", loc="left", fontsize=9.8)
    _note(fig, "")
    return _save(fig, f"fig07_rank_change_4_to_5_h{h}.png")


# ---------------------------------------------------------------------------------------------
# 8. Placebo
# ---------------------------------------------------------------------------------------------
def fig_placebo(pl: pd.DataFrame, eff: pd.DataFrame) -> str:
    if pl.empty:
        return ""
    g = pl[pl.model != "MEDIAN OF 10 ML"]
    med = pl[pl.model == "MEDIAN OF 10 ML"].iloc[0]
    e54 = eff[(eff.pair == "5 vs 4") & (eff.horizon == 1) & (eff.model.isin(C.ML_MODELS))].set_index("model")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    y = np.arange(len(g))
    ax.errorbar(g["ratio_6_vs_4"], y - 0.13, xerr=[g["ratio_6_vs_4"] - g["ratio_ci_low"], g["ratio_ci_high"] - g["ratio_6_vs_4"]],
                fmt="o", color=DESIGN_COLOR[6], ms=5, capsize=2, label="Design 6 vs 4 (placebo: gold lagged 20 working days)")
    ax.errorbar(e54.loc[g["model"], "mse_ratio"], y + 0.13,
                xerr=[e54.loc[g["model"], "mse_ratio"] - e54.loc[g["model"], "ratio_ci_low"], e54.loc[g["model"], "ratio_ci_high"] - e54.loc[g["model"], "mse_ratio"]],
                fmt="D", color=DESIGN_COLOR[5], ms=4.5, capsize=2, label="Design 5 vs 4 (current gold)")
    ax.axvline(1.0, color="#444444", lw=1)
    ax.axvspan(med.ratio_ci_low, med.ratio_ci_high, color=DESIGN_COLOR[6], alpha=0.15, lw=0)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[m] for m in g["model"]], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("MSE ratio at h = 1 (< 1 = the gold design is better than design 4)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=8)
    verdict = med["verdict"].split(":")[0]
    ax.set_title(f"Placebo check, 10 ML models: median ratio 6 vs 4 = {med.ratio_6_vs_4:.3f} (95% CI {med.ratio_ci_low:.3f}-{med.ratio_ci_high:.3f}) -> {verdict}", loc="left", fontsize=9.3)
    _note(fig, "Shaded band: 95% interval of the median ratio 6 vs 4. The placebo passes if its upper bound is not below 1.")
    return _save(fig, "fig08_placebo.png")


# ---------------------------------------------------------------------------------------------
# 9. Structural against the complex models
# ---------------------------------------------------------------------------------------------
def fig_structural(LS: dict, mcs_sizes: pd.DataFrame, h: int) -> str:
    ls = LS[h]
    names = C.ALL_MODELS + [C.STRUCTURAL]
    mse = pd.Series({m: ls.mse[ls.i(5, m)] for m in names}).sort_values()
    row = mcs_sizes[(mcs_sizes.design == 5) & (mcs_sizes.horizon == h) & (mcs_sizes.view == "pooled+Structural")].iloc[0]
    members = set(row["members"].split(";"))
    fig, ax = plt.subplots(figsize=(7.0, 7.2))
    y = np.arange(len(mse))
    cols = [FAMILY_COLOR[C.FAMILY[m]] for m in mse.index]
    e = int(np.floor(np.log10(float(mse.max()))))
    sc = 10.0 ** e
    ax.barh(y, mse.values / sc, color=cols, alpha=0.9, height=0.7)
    for yi, m in zip(y, mse.index):
        if m in members:
            ax.text(mse[m] / sc, yi, "  in 90% MCS", va="center", fontsize=7.6, color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[m] for m in mse.index], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel(r"Test MSE of the h-day return, design 5 ($\times 10^{%d}$)" % e)
    ax.legend(handles=[Patch(color=FAMILY_COLOR[f], label=f) for f in ("DL", "ML", "Structural")], loc="upper right")
    ax.set_title(f"Design 5, h = {h}: Structural formula against 21 models ({len(members)} of 22 in the 90% MCS)", loc="left")
    _note(fig, "Being inside the MCS means 'not shown to be worse', not 'shown to be equal'.")
    return _save(fig, f"fig09_structural_h{h}.png")


# ---------------------------------------------------------------------------------------------
# 10-13 robustness
# ---------------------------------------------------------------------------------------------
def fig_walk_forward(pairs_df: pd.DataFrame, summ: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    folds = sorted(pairs_df["fold"].unique())
    for pn in pairs_df["pair"].unique():
        g = pairs_df[pairs_df.pair == pn].sort_values("fold")
        ax.plot(g["fold"], g["median_mse_ratio"], marker=PAIR_MARKER[pn], color=PAIR_COLOR[pn], lw=1.6, ms=5.5, label=f"{pn}")
    ax.axhline(1.0, color="#444444", lw=1)
    ax.axhline(C.RQ_TIME_MEDIAN, color=MUTED, lw=0.9, ls="--")
    ax.axhline(C.RQ_CONTENT_MEDIAN, color=MUTED, lw=0.9, ls="--")
    ax.text(folds[-1] + 0.05, C.RQ_TIME_MEDIAN, f"{C.RQ_TIME_MEDIAN:.2f}", fontsize=7.5, va="bottom", color=MUTED)
    ax.text(folds[-1] + 0.05, C.RQ_CONTENT_MEDIAN, f"{C.RQ_CONTENT_MEDIAN:.2f}", fontsize=7.5, va="top", color=MUTED)
    ax.set_xticks(folds)
    ax.set_xticklabels([f"fold {k}" for k in folds])
    ax.set_ylabel("Median MSE ratio over 10 ML models (h = 1)")
    ax.set_title(f"Walk-forward check: the effects in {len(folds)} consecutive test blocks (expanding window, models refitted)", loc="left", fontsize=9.6)
    ax.legend(ncol=2, fontsize=8)
    _note(fig, "Dashed lines: decision thresholds 0.95 (time) and 0.90 (content).")
    return _save(fig, "fig10_walk_forward.png")


def fig_seed_robustness(seed_runs: pd.DataFrame, h: int = 1) -> str:
    g = seed_runs[seed_runs.horizon == h]
    models = list(C.MODELS_MULTISEED)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, m in enumerate(models):
        s = g[g.model == m].sort_values("seed")
        main = s[s.seed == C.SEED]
        oth = s[s.seed != C.SEED]
        ax.scatter(oth["mse_ratio_5_vs_4"], [i] * len(oth), color="#7F7F7F", s=26, zorder=3)
        ax.scatter(main["mse_ratio_5_vs_4"], [i] * len(main), color="#D55E00", marker="D", s=40, zorder=4)
    ax.axvline(1.0, color="#444444", lw=1)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([LABEL[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel(f"MSE ratio, design 5 vs 4 (h = {h}; < 1 = gold helps)")
    ax.legend(handles=[Line2D([0], [0], marker="D", color="#D55E00", lw=0, label=f"main seed {C.SEED}"),
                       Line2D([0], [0], marker="o", color="#7F7F7F", lw=0, label="additional seeds")], loc="best")
    ax.set_title("Seed robustness of the content effect (six deep-learning models)", loc="left")
    _note(fig, "")
    return _save(fig, f"fig11_seed_robustness_h{h}.png")


def _wrap_label(text: str, width: int = 24) -> str:
    """Put the parenthetical on its own lines so that neighbouring tick labels never overlap."""
    import textwrap
    head, _, tail = text.partition(" (")
    if not tail:
        return text
    return "\n".join([head] + textwrap.wrap("(" + tail, width))


def fig_subperiods(sub: pd.DataFrame) -> str:
    if sub.empty:
        return ""
    subs = list(sub["subsample"].unique())
    pairs = ["4 vs 2", "5 vs 3", "5 vs 4", "3 vs 2"]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    w = 0.19
    for j, pn in enumerate(pairs):
        g = sub[sub.pair == pn].set_index("subsample").reindex(subs)
        x = np.arange(len(subs)) + (j - 1.5) * w
        ax.errorbar(x, g["median_mse_ratio"], yerr=[g["median_mse_ratio"] - g["ci_low"], g["ci_high"] - g["median_mse_ratio"]],
                    fmt=PAIR_MARKER[pn], color=PAIR_COLOR[pn], ms=6, capsize=2.5, label=pn)
    ax.axhline(1.0, color="#444444", lw=1)
    ax.set_xticks(range(len(subs)))
    ax.set_xticklabels([_wrap_label(s) for s in subs], fontsize=7.6)
    ax.set_ylabel("Median MSE ratio over 21 models (h = 1)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Time and content effects in sub-periods of the test set (95% block-bootstrap interval)", loc="left", fontsize=9.8)
    _note(fig, "")
    return _save(fig, "fig12_subperiods.png")


def fig_sensitivity(sens: pd.DataFrame) -> str:
    g = sens[sens.model == "MEDIAN OF 10 ML"].sort_values("horizon")
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.arange(len(g))
    ax.plot(x, g["ratio_5_vs_4_first_update"], marker="o", color="#0072B2", label="first Antam update of the day (main)")
    ax.errorbar(x, g["ratio_5_vs_4_last_update"], yerr=[g["ratio_5_vs_4_last_update"] - g["ci_low_last"], g["ci_high_last"] - g["ratio_5_vs_4_last_update"]],
                fmt="s--", color="#D55E00", capsize=2.5, label="last Antam update of the day")
    ax.axhline(1.0, color="#444444", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"h = {h}" for h in g["horizon"]])
    ax.set_ylabel("Median MSE ratio, design 5 vs 4 (10 ML models)")
    ax.legend(fontsize=8)
    ax.set_title("Sensitivity to the Antam price convention", loc="left")
    _note(fig, "")
    return _save(fig, "fig13_sensitivity_last_update.png")


# ---------------------------------------------------------------------------------------------
# 14. Example forecasts, 15. MOSSA, 16. Pilot 0, 17. ratio heat map by horizon
# ---------------------------------------------------------------------------------------------
def fig_forecast_example(store, model: str, h: int = 1, n_last: int = 160) -> str:
    from .runner import Cell
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.34})
    a2, a5 = store.get(Cell("main", 2, model, h)), store.get(Cell("main", 5, model, h))
    dates = pd.to_datetime(a5["tdate_test"])[-n_last:]
    actual = a5["pT_test"][-n_last:]
    f2 = (a2["p0_test"] * (1 + a2["r_hat_test"]))[-n_last:]
    f5 = (a5["p0_test"] * (1 + a5["r_hat_test"]))[-n_last:]
    axes[0].plot(dates, actual / 1e6, color="#222222", lw=1.8, label="Antam price (actual)")
    axes[0].plot(dates, f2 / 1e6, color=DESIGN_COLOR[2], lw=1.1, label="Forecast, design 2 (W1, macro)")
    axes[0].plot(dates, f5 / 1e6, color=DESIGN_COLOR[5], lw=1.1, label="Forecast, design 5 (W2, macro + gold)")
    axes[0].set_ylabel("Million IDR per gram")
    axes[0].legend(fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    fig.suptitle(f"{LABEL[model]}, h = {h}: last {n_last} test days", x=0.01, ha="left", fontsize=10.5, y=0.995)
    axes[1].plot(dates, (f2 - actual) / 1e3, color=DESIGN_COLOR[2], lw=1.0, label="Error, design 2")
    axes[1].plot(dates, (f5 - actual) / 1e3, color=DESIGN_COLOR[5], lw=1.0, label="Error, design 5")
    axes[1].axhline(0, color="#444444", lw=0.8)
    axes[1].set_ylabel("Forecast error (thousand IDR)")
    axes[1].legend(fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    _note(fig, "")
    return _save(fig, f"fig14_forecast_example_{model}_h{h}.png")


def fig_mossa(results: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    for d, c in ((1, DESIGN_COLOR[1]), (2, DESIGN_COLOR[2])):
        r = results.get(d)
        if not r:
            continue
        it = [x["iter"] for x in r["history"]]
        axes[0].plot(it, [x["best_fit"] for x in r["history"]], color=c, lw=1.6, marker="o", ms=3, label=f"design {d}: lr={r['lr']:.1e}, wd={r['wd']:.1e}")
        tr = pd.DataFrame(r["trace"])
        sc = axes[1].scatter(np.log10(tr["lr"]), tr["wd"], c=np.log10(tr["fit"].clip(upper=tr["fit"].quantile(0.95))), s=12, alpha=0.6,
                             cmap="viridis_r", marker="o" if d == 1 else "^")
        axes[1].scatter([np.log10(r["lr"])], [r["wd"]], marker="*", s=130, color="#D55E00", zorder=5)
        axes[1].annotate(f"D{d}", (np.log10(r["lr"]), r["wd"]), xytext=(6, 5), textcoords="offset points", fontsize=8, color="#D55E00")
    axes[0].set_xlabel("MOSSA iteration")
    axes[0].set_ylabel("Best validation MSE of the return (h = 20)")
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    axes[0].legend(fontsize=8)
    axes[0].set_title("Convergence of the search", loc="left")
    if "sc" in locals():
        cb = fig.colorbar(sc, ax=axes[1], fraction=0.045, pad=0.02)
        cb.set_label("log10 validation MSE (clipped at P95)", fontsize=8)
    axes[1].set_xlabel("log10 learning rate")
    axes[1].set_ylabel("Weight decay")
    axes[1].set_title("Evaluated candidates (star = selected)", loc="left")
    _note(fig, "Simplified single-objective Sparrow Search; fitness uses validation rows only.")
    return _save(fig, "fig15_mossa_search.png")


def fig_pilot0(pilot: dict) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    ll = pilot["lead_lag"]["correlations"]
    nm = {"session_before_last_born": "session before\nthe last born", "last_born_session": "last session born\nbefore the update",
          "session_after_update": "session born\nafter the update"}
    axes[0].bar([nm[k] for k in ll], list(ll.values()), color=["#BBBBBB", "#D55E00", "#BBBBBB"])
    axes[0].set_ylabel("Correlation with the Antam daily return")
    axes[0].set_title("Antam dates against gold (GC) sessions", loc="left", fontsize=9.5)
    axes[0].tick_params(axis="x", labelsize=7.5)
    jl = pilot["jisdor_lag"]["correlations"]
    axes[1].bar([f"lag {int(k):+d}" for k in jl], list(jl.values()), color=["#BBBBBB", "#D55E00", "#BBBBBB"])
    axes[1].set_title("JISDOR dates against Yahoo USD/IDR", loc="left", fontsize=9.5)
    r = pilot.get("ratio")
    if r:
        axes[2].errorbar([0], [r["median_ratio"]], yerr=[[r["median_ratio"] - r["lo"]], [r["hi"] - r["median_ratio"]]], fmt="o", color="#D55E00", capsize=4, ms=7)
        for v, t in ((C.PILOT_TIERS["q2_max_upper"], "0.70: Q2 if the upper bound is below"), (C.PILOT_TIERS["q3_max_upper"], "0.90: Q3 if the upper bound is below")):
            axes[2].axhline(v, color=MUTED, ls="--", lw=0.9)
            axes[2].text(0.45, v, t, fontsize=7.5, va="bottom", ha="right", color=MUTED)
        axes[2].axhline(1.0, color="#444444", lw=1)
        axes[2].set_xlim(-0.5, 0.5)
        axes[2].set_xticks([])
        axes[2].set_ylabel("MSE ratio, design 5 vs 2 (validation, h = 1)")
        axes[2].set_title("Pilot 0 ratio (median of 3 fast ML models)", loc="left", fontsize=9.5)
    fig.tight_layout()
    _note(fig, "")
    return _save(fig, "fig16_pilot0.png")


def fig_shapley(tab: pd.DataFrame) -> str:
    """Share of the mean absolute Shapley value by variable, for the representative models on design 5."""
    hs = sorted(tab["horizon"].unique())
    order = tab.groupby("variable")["share_of_total"].mean().sort_values(ascending=True).index.tolist()
    models = list(dict.fromkeys(tab["model"]))
    colors = ["#0072B2", "#009E73", "#D55E00", "#CC79A7"]
    marks = ["o", "s", "D", "^"]
    fig, axes = plt.subplots(1, len(hs), figsize=(5.6 * len(hs), 5.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, hs):
        for k, m in enumerate(models):
            g = tab[(tab.model == m) & (tab.horizon == h)].set_index("variable")["share_of_total"]
            ax.scatter([100 * g.get(v, np.nan) for v in order], np.arange(len(order)) + (k - (len(models) - 1) / 2) * 0.16,
                       color=colors[k], marker=marks[k], s=34, label=f"{LABEL[m]} ({C.FAMILY[m]})", zorder=3)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=8.5)
        ax.set_xlabel("Share of the mean |Shapley value| (%)")
        ax.set_title(f"h = {h}", loc="left", fontsize=10)
        ax.set_xlim(left=0)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Which variables drive the forecasts of design 5 (W2 / macro + gold)?", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _note(fig, "Permutation-sampling Shapley values by variable (Antam history grouped), test rows, return units.")
    return _save(fig, "fig19_shapley_importance.png")


def fig_ratio_heatmap(eff: pd.DataFrame, pair: str = "5 vs 4") -> str:
    order = C.DL_MODELS + C.ML_MODELS
    g = eff[eff.pair == pair]
    hs = sorted(g["horizon"].unique())
    R = g.pivot(index="model", columns="horizon", values="mse_ratio").loc[order, hs]
    Q = g.pivot(index="model", columns="horizon", values="dm_bh_reject").loc[order, hs]
    fig, ax = plt.subplots(figsize=(5.6, 7.2))
    im = ax.imshow(np.log2(R.to_numpy()), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, f"{R.iloc[i, j]:.2f}" + ("*" if bool(Q.iloc[i, j]) else ""), ha="center", va="center", fontsize=7.6,
                    color="white" if abs(np.log2(R.iloc[i, j])) > 1.6 else INK)
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"h = {h}" for h in hs])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[m] for m in order], fontsize=8.3)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.set_ticklabels(["0.25", "0.5", "1", "2", "4"])
    cb.set_label("MSE ratio (< 1 = the first design of the pair is better)")
    ax.set_title(f"MSE ratio, design {pair} by model and horizon", loc="left", fontsize=10)
    _note(fig, "* = passes Benjamini-Hochberg (q = 0.05) within its horizon (DM-HLN, one-sided).")
    return _save(fig, f"fig17_ratio_heatmap_{pair.replace(' ', '_')}.png")


def fig_horizon_mse(metrics: pd.DataFrame) -> str:
    sub = metrics[(metrics.design.isin(C.MAIN_DESIGNS)) & (metrics.model != C.STRUCTURAL)]
    med = sub.groupby(["design", "horizon"])["mse_return"].median().reset_index()
    hs = sorted(med["horizon"].unique())
    xpos = {h: i for i, h in enumerate(hs)}
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for d in C.MAIN_DESIGNS:
        g = med[med.design == d].sort_values("horizon")
        ax.plot([xpos[h] for h in g["horizon"]], g["mse_return"], marker="o", color=DESIGN_COLOR[d], lw=1.6, label=f"{d}: {DESIGN_LABEL[d]}")
    ax.set_yscale("log")
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"h = {h}" for h in hs])
    ax.set_xlabel("Forecast horizon (Antam working days)")
    ax.set_ylabel("Median test MSE of the return across 21 models")
    ax.legend(fontsize=8)
    ax.set_title("Median test MSE of the return by design and horizon", loc="left", fontsize=10)
    _note(fig, "")
    return _save(fig, "fig18_mse_by_horizon.png")


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------
def make_main_figures(res: dict, store=None, log=print) -> list:
    out = [fig_information_timeline()]
    hs = sorted(res["effects_summary"]["horizon"].unique())
    out.append(fig_effect_vs_horizon(res["effects_summary"]))
    for h in [x for x in (1, 5) if x in hs]:
        out.append(fig_ratio_by_model(res["effects"], h))
        out.append(fig_mse_heatmap(res["metrics"], h))
        out.append(fig_rank_views(res["rankings"], res["mcs"], h))
        out.append(fig_rank_change(res["rank_change_4_to_5"], h))
        out.append(fig_structural(res["LS"], res["mcs_sizes"], h))
    out.append(fig_variance_shares(res["variance_shares"]))
    out.append(fig_placebo(res["placebo"], res["effects"]))
    out.append(fig_ratio_heatmap(res["effects"], "5 vs 4"))
    out.append(fig_ratio_heatmap(res["effects"], "4 vs 2"))
    out.append(fig_horizon_mse(res["metrics"]))
    if store is not None:
        from .robustness import load_representatives
        reps = load_representatives() or []
        ml_rep = [m for m in reps if C.FAMILY[m] == "ML"]
        for m in ([ml_rep[0]] if ml_rep else []) + ["dpformer"]:
            out.append(fig_forecast_example(store, m, 1))
    out = [p for p in out if p]
    log(f"{len(out)} figures written to {fig_dir()}")
    return out


def make_robustness_figures(rob: dict, log=print) -> list:
    out = []
    if "walk_forward_pairs" in rob:
        out.append(fig_walk_forward(rob["walk_forward_pairs"], rob["walk_forward_summary"]))
    if "seed_runs" in rob:
        out.append(fig_seed_robustness(rob["seed_runs"], 1))
    if "subperiods" in rob and len(rob["subperiods"]):
        out.append(fig_subperiods(rob["subperiods"]))
    if "sensitivity_last_update" in rob:
        out.append(fig_sensitivity(rob["sensitivity_last_update"]))
    out = [p for p in out if p]
    log(f"{len(out)} robustness figures written to {fig_dir()}")
    return out
