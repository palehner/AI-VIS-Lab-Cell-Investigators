"""Figures of the Phase 2 notebook. Colour = degradation, hollow marker / dashed line = restored."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis as a

COLOR = {"clean": "#257de0", "noise": "#f47230", "blur": "#00b894"}
KIND = {0: ("background", "#8a8a8a"), 1: ("cell boundary", "#f2a600"), 2: ("cell interior", "#6a4ce2")}
STAGE_LABELS = ["enc1\n(full res.)", "enc2\n(1/2)", "enc3\n(1/4)", "enc4\n(1/8)"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True, "font.size": 10, "legend.frameon": False})


def style(v):
    restored = "+" in v
    return {"color": COLOR[v.split("+")[0]], "ls": {"deblur": ":", "denoise": "--"}.get(v.split("+")[-1], "-"),
            "marker": {"deblur": "s", "denoise": "D"}.get(v.split("+")[-1], "o"),
            "mfc": "white" if restored else COLOR[v.split("+")[0]], "lw": 2, "ms": 7}


def dots(ax, labels, values, colors, hollow=None, fmt="{:.2f}"):
    """values: one array (one number per image) per row. Mean with 95 % bootstrap interval."""
    for i, (v, c) in enumerate(zip(values, colors)):
        m, lo, hi = a.boot(v)
        ax.plot([lo, hi], [i, i], color=c, lw=2)
        ax.plot(m, i, "o", ms=8, color=c, mfc="white" if hollow and hollow[i] else c)
        ax.annotate(fmt.format(m), (hi, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)


def behaviour(data):
    ap = a.ap_table(data)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    dots(ax, a.VARIANTS, [ap[v] for v in a.VARIANTS], [COLOR[v.split("+")[0]] for v in a.VARIANTS],
         ["+" in v for v in a.VARIANTS])
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"AP@0.5 (mean of {len(data)} images, 95 % interval; hollow = restored input)")
    plt.tight_layout()
    plt.show()


def output_failure(data):
    c = a.cell_table(data)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True, sharey=True)
    for ax, (bad, group) in zip(axes, [(b, g) for b in ("noise", "blur") for g in ("kept", "lost")]):
        s = c[(c.bad == bad) & (c.group == group)]
        ax.scatter(s[f"{bad}|fg"], s[f"{bad}|flow_cos"], s=10, alpha=0.35, color=COLOR[bad], lw=0)
        ax.set_title(f"{bad}: {group} cells (n={len(s)})")
        ax.set_xlabel("share of the cell called foreground")
    axes[0].set_ylabel("agreement with the true flow (cosine)")
    plt.tight_layout()
    plt.show()


def pca_images(data):
    """Colleague's part A (i): one point per image."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for k, ax in enumerate(axes):
        M = {v: np.stack([d["img_mean"][v][k] for d in data]).astype(np.float32) for v in a.VARIANTS}
        m = a.pca_fit(np.concatenate([M["clean"], M["noise"], M["blur"]]))
        for v in ["clean", "noise", "noise+denoise", "blur", "blur+deblur"]:
            q, st = a.pca_apply(m, M[v]), style(v)
            ax.plot(q[:, 0], q[:, 1], ls="", marker=st["marker"], color=st["color"], mfc=st["mfc"],
                    ms=6, alpha=0.8, label=v)
        ax.set_title(a.STAGES[k])
        ax.set_xlabel(f"PC1 ({m['ratio'][0]:.0%})")
        ax.set_ylabel(f"PC2 ({m['ratio'][1]:.0%})")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.show()


def pca_pixels(data, n=2500):
    """Colleague's part A (ii): one point per pixel. The axes are fitted on clean pixels only."""
    names = ["clean", "noise", "noise+denoise", "blur", "blur+deblur"]
    fig, axes = plt.subplots(len(names), 4, figsize=(14, 15), sharex="col", sharey="col")
    rng = np.random.default_rng(0)
    for k in range(4):
        X, _, kind, _ = a.stack(data, "clean", k)
        m = a.pca_fit(X)
        pick = rng.permutation(len(kind))[:n]
        lim = None
        for ax, v in zip(axes[:, k], names):
            q = a.pca_apply(m, a.stack(data, v, k)[0][pick])
            if lim is None:
                lim = np.percentile(q, [0.5, 99.5], axis=0)
                lim = lim + np.array([[-1], [1]]) * 0.35 * (lim[1] - lim[0])
            # random drawing order (pick is shuffled), so that no class hides the others
            ax.scatter(q[:, 0], q[:, 1], s=6, alpha=0.5, lw=0, c=[KIND[c][1] for c in kind[pick]])
            for label, color in KIND.values():
                ax.scatter([], [], s=6, color=color, label=label)
            ax.set_xlim(*lim[:, 0])
            ax.set_ylim(*lim[:, 1])
            if k == 0:
                ax.set_ylabel(v)
        axes[0, k].set_title(f"{a.STAGES[k]} (PC1+2: {m['ratio'].sum():.0%} of variance)")
    axes[0, 3].legend(markerscale=3, loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.show()


def lines(ax, table, variants):
    for v in variants:
        ax.plot(range(4), table.loc[v, a.STAGES], label=v, **style(v))
    ax.set_xticks(range(4), STAGE_LABELS)


def drift_plot(drift):
    t = drift.groupby(["variant", "stage"]).drift.mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    lines(axes[0], t, ["noise", "noise+denoise"])
    lines(axes[1], t, ["blur", "blur+denoise", "blur+deblur"])
    for ax in axes:
        ax.set_ylim(0, None)
        ax.legend()
    axes[0].set_ylabel("distance to the clean activation\n(1 = spread of the clean pixels)")
    plt.tight_layout()
    plt.show()


def probe_plot(probe):
    t = probe.groupby(["task", "mode", "variant", "stage"]).acc.mean().unstack()
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True, sharey="row")
    for row, task in enumerate(a.TASKS):
        for col, (bad, mode) in enumerate([(b, m) for b in ("noise", "blur") for m in ("frozen", "refitted")]):
            ax = axes[row, col]
            names = ["clean", "noise", "noise+denoise"] if bad == "noise" else \
                ["clean", "blur", "blur+denoise", "blur+deblur"]
            lines(ax, t.loc[(task, mode)], names)
            ax.set_title(f"{bad}, {mode} probe", fontsize=10)
        axes[row, 0].set_ylabel(f"{task}\nbalanced accuracy (0.5 = chance)")
    axes[0, 1].legend(loc="lower right", fontsize=8)
    axes[0, 3].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.show()


def patch_plot(data, splits=None):
    r = a.recovery(data)
    sites = list(dict.fromkeys(r.site))
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharex=True, sharey=True)
    titles = {"heal": "clean stage put into the {} run\nlost cells that come back",
              "corrupt": "{} stage put into the clean run\nlost cells that also get lost here"}
    for ax, (d, bad) in zip(axes, [(d, b) for d in titles for b in ("noise", "blur")]):
        s = r[(r.direction == d) & (r.bad == bad)]
        dots(ax, sites, [s[s.site == x]["share"] for x in sites], [COLOR[bad]] * len(sites))
        ax.set_title(titles[d].format(bad), fontsize=10)
        ax.set_xlim(0, 1.1)
        ax.set_xlabel("share (mean over images)")
    plt.tight_layout()
    plt.show()
