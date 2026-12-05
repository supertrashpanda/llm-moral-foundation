"""
Figures comparing the four LLMs and the ensemble (called from cross_model.ipynb).

    mf.performance_models(t1, "fig3_majority_models", OUT)   # Figure 3
    mf.agreement_models(t1, "fig4_agreement_models", OUT)    # Figure 4

t1: {model name: Table 1 DataFrame from make_tables.table1()}.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LLM, HUMAN = "#2a78d6", "#eb6834"         # blue = LLM, orange = humans
INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e4e3de"
NAMES = {"moral_rhetoric": "Moral rhetoric", "care": "Care", "fairness": "Fairness",
         "loyalty": "Loyalty", "authority": "Authority", "sanctity": "Sanctity",
         "foundations (mean)": "Moral Foundations (mean)"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})


def _rows(ax, n):
    ax.set_ylim(-0.6, n - 0.4)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


MODEL_STYLE = {   # fixed colour + shape per model, reused in every figure
    "gpt-6-luna":           ("#2a78d6", "o"),
    "Claude Haiku 5.5":     ("#d4692a", "D"),
    "Gemma-4-31B-it":       ("#1a9e77", "s"),
    "Qwen2.5-32B-Instruct": ("#8e5bd0", "^"),
    "Ensemble":             ("#2b2b29", "*"),
}


DISPLAY = {"gpt-6-luna": "GPT-6 Luna"}   # API id -> name shown in legends


def _label(name):
    return DISPLAY.get(name, name)


def _style(name):
    """Colour and marker for a model; any name starting with 'Ensemble' gets the ensemble style."""
    name = {v: k for k, v in DISPLAY.items()}.get(name, name)
    if name in MODEL_STYLE:
        return MODEL_STYLE[name]
    return MODEL_STYLE["Ensemble"] if name.startswith("Ensemble") else (LLM, "o")


def agreement_models(tables, fname, out, refs=(0.667, 0.8), human=None,
                     title="LLM–human vs. human–human agreement, baseline condition "
                           "(standard prompt, 0-shot)"):
    """Figure 4 for several models.
    tables: {model name: table1 DataFrame (index = label)}, in the order to draw them.
    Human benchmark (mean, min, max over coder pairs) is read from the first table, or from
    `human` (a DataFrame with human_human_alpha_mean/min/max) if the tables lack min/max."""
    first = next(iter(tables.values()))
    h = first if human is None else human
    labels = [l for l in NAMES if l in first.index]
    n, k = len(labels), len(tables)
    offs = np.linspace(-0.27, 0.27, k) if k > 1 else [0.0]
    fig, ax = plt.subplots(figsize=(9.6, 0.62 * n + 1.4))
    for r in refs:
        ax.axvline(r, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
        ax.text(r, -0.75, f"{r:g}", color=MUTED, fontsize=8, ha="center", va="bottom")
    for i, l in enumerate(labels):
        ax.plot([h.loc[l, "human_human_alpha_min"], h.loc[l, "human_human_alpha_max"]], [i, i],
                color="#d9d8d2", linewidth=9, solid_capstyle="round", zorder=1)
    from matplotlib.lines import Line2D
    ring = ax.scatter(h.loc[labels, "human_human_alpha_mean"], range(n), s=120, facecolor="white",
                      edgecolor=INK, linewidth=1.6, zorder=2)
    model_h = []
    for (name, t), off in zip(tables.items(), offs):
        col, mk = _style(name)
        model_h.append(ax.scatter(t.loc[labels, "alpha_vs_coders_mean"], np.arange(n) + off,
                                  s=58 if mk != "*" else 110, color=col, marker=mk,
                                  edgecolor="white", linewidth=0.9, zorder=3, label=name))
    ax.set_yticks(range(n), [NAMES[l] for l in labels])
    ax.axhline(n - 1.5, color=GRID, linewidth=0.8)
    _rows(ax, n)
    ax.set_xlabel("Krippendorff's $\\alpha$")
    # two legends, each with a title that says exactly what is averaged
    bar = Line2D([], [], color="#d9d8d2", linewidth=7, solid_capstyle="round")
    leg1 = ax.legend([ring, bar], ["Mean over the 3 coder pairs", "Range over the 3 coder pairs"],
                     title="Human–human agreement", loc="lower left", bbox_to_anchor=(0.0, 1.03),
                     ncol=2, frameon=False, fontsize=8, title_fontsize=8.5, handlelength=2.0,
                     handletextpad=0.9, columnspacing=1.6, alignment="left")
    ax.add_artist(leg1)
    ax.legend(model_h, [_label(m) for m in tables], loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=k if k <= 4 else 3,
              title="LLM–human agreement: mean of the LLM's α with each coder",
              frameon=False, fontsize=8, title_fontsize=8.5, handletextpad=0.3,
              columnspacing=1.0, alignment="left")
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=78 if k <= 4 else 96)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/{fname}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def performance_models(tables, fname, out, refs=(0.667, 0.8),
                       title="Agreement with the human majority vote, baseline condition "
                             "(standard prompt, 0-shot)"):
    """Figure 3 for several models: alpha between each LLM (or ensemble) and the human
    majority vote, one row per label. tables: {model name: table1 DataFrame}."""
    from matplotlib.lines import Line2D
    first = next(iter(tables.values()))
    labels = [l for l in NAMES if l in first.index]
    n, k = len(labels), len(tables)
    # each label gets its own band; each model its own lane inside the band
    offs = np.linspace(-0.36, 0.36, k) if k > 1 else [0.0]
    fig, ax = plt.subplots(figsize=(9.6, 0.95 * n + 1.3))
    for i in range(n):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f4f3ef", zorder=0, linewidth=0)
        for off in offs:
            ax.axhline(i + off, color="#e4e2dc", linewidth=0.6, zorder=1)
    for r in refs:
        ax.axvline(r, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=2)
        ax.text(r, -0.55, f"{r:g}", color=MUTED, fontsize=8, ha="center", va="bottom")
    handles = []
    for (name, t), off in zip(tables.items(), offs):
        col, mk = _style(name)
        handles.append(ax.scatter(t.loc[labels, "alpha_vs_majority"], np.arange(n) + off,
                                  s=52 if mk != "*" else 105, color=col, marker=mk,
                                  edgecolor="white", linewidth=0.8, zorder=3))
    ax.set_yticks(range(n), [NAMES[l] for l in labels])
    ax.axhline(n - 1.5, color=MUTED, linewidth=0.9, zorder=2)
    _rows(ax, n)
    ax.set_ylim(n - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Krippendorff's $\\alpha$ with the human majority vote")
    ax.legend(handles, [_label(m) for m in tables], loc="lower left", bbox_to_anchor=(0.0, 1.06),
              ncol=k if k <= 4 else 3, frameon=False, fontsize=8, handletextpad=0.3,
              columnspacing=1.0)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=52 if k <= 4 else 66)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/{fname}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
