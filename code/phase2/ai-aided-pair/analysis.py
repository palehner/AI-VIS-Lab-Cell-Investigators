"""Statistics of Phase 2. Reads the cache files of extract.py, no neural network needed."""
import glob
import gzip
import os
import pickle

import numpy as np
import pandas as pd

import p2lib as p

VARIANTS = ["clean", "clean+denoise", "noise", "noise+denoise", "blur", "blur+denoise", "blur+deblur"]
STAGES = p.STAGES


def lost_and_kept(status, bad):
    """Lost: matched on the clean image but not on the degraded one. Kept: matched on both."""
    ok = status["clean"] == "matched"
    return np.where(ok & (status[bad] != "matched"))[0], np.where(ok & (status[bad] == "matched"))[0]


def size_matched_pairs(area, lost, kept, max_ratio=1.25):
    """Greedy pairs (lost, kept) with similar area. Every cell is used at most once."""
    kept, pairs = list(kept), []
    for c in lost:
        if not kept:
            break
        ratio = [max(area[c], area[k]) / min(area[c], area[k]) for k in kept]
        j = int(np.argmin(ratio))
        if ratio[j] <= max_ratio:
            pairs.append((int(c), int(kept.pop(j))))
    return pairs


def load(split="phase1"):
    out = []
    for f in sorted(glob.glob(os.path.join(p.CACHE, f"extract_{split}_*.pkl.gz"))):
        with gzip.open(f, "rb") as fh:
            out.append(pickle.load(fh))
    return out


def boot(values, n=2000, seed=0):
    """Mean and 95 % bootstrap interval. values: ONE number per image (images are the independent unit)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def table(rows):
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- behaviour
def ap_table(data):
    return pd.DataFrame([{"id": d["id"], **d["ap"]} for d in data]).set_index("id")


def cell_table(data):
    """One row per cell, per degradation."""
    rows = []
    for d in data:
        for bad in ("noise", "blur"):
            lost, kept = lost_and_kept(d["status"], bad)
            for group, idx in (("lost", lost), ("kept", kept)):
                for c in idx:
                    r = {"id": d["id"], "bad": bad, "group": group, "cell": c, "area": d["area"][c],
                         "rel_diam": np.sqrt(d["area"][c] * 4 / np.pi) / d["diam"],
                         "status": d["status"][bad][c]}
                    for v in VARIANTS:
                        for key in ("fg", "cellprob", "flow_cos", "flow_mag"):
                            r[f"{v}|{key}"] = d["out"][v][key][c]
                        r[f"{v}|matched"] = d["status"][v][c] == "matched"
                    rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- representation
def stack(data, variant, k):
    X = np.concatenate([d["feat"][variant][k] for d in data]).astype(np.float32)
    img = np.concatenate([np.full(len(d["kind"]), i) for i, d in enumerate(data)])
    kind = np.concatenate([d["kind"] for d in data])
    cell = np.concatenate([d["cell"] for d in data])
    return X, img, kind, cell


def pca_fit(X, n=2):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w, v = np.linalg.eigh(np.cov(Z, rowvar=False))
    order = np.argsort(w)[::-1]
    return {"mu": mu, "sd": sd, "V": v[:, order[:n]], "ratio": w[order[:n]] / w.sum()}


def pca_apply(m, X):
    return (X - m["mu"]) / m["sd"] @ m["V"]


def drift(data):
    """Distance to the clean activation of the same pixel, relative to the spread of clean activations.

    0 = same activation as on the clean image, 1 = as far away as a typical clean pixel is from the mean.
    """
    rows = []
    for k, stage in enumerate(STAGES):
        C, img, kind, _ = stack(data, "clean", k)
        mu, sd = C.mean(0), C.std(0) + 1e-6
        spread = np.sqrt((((C - mu) / sd) ** 2).sum(1).mean())
        for v in VARIANTS[1:]:
            X = stack(data, v, k)[0]
            d = np.sqrt((((X - C) / sd) ** 2).sum(1)) / spread
            for i in range(len(data)):
                rows.append({"stage": stage, "variant": v, "id": data[i]["id"], "drift": d[img == i].mean()})
    return pd.DataFrame(rows)


TASKS = {"cell vs background": (2, 0), "cell interior vs boundary": (2, 1)}


def fit_ridge(X, y, lam=10.0):
    """Linear read-out (least squares classifier) with balanced classes."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.where(y > 0, 0.5 / (y > 0).mean(), 0.5 / (y < 0).mean()).astype(np.float32)
    zm, ym = (w[:, None] * Z).sum(0) / w.sum(), (w * y).sum() / w.sum()
    A = ((Z - zm) * w[:, None]).T @ (Z - zm) + lam * np.eye(Z.shape[1], dtype=np.float32)
    b = np.linalg.solve(A, ((Z - zm) * w[:, None]).T @ (y - ym))
    return lambda Q: ((Q - mu) / sd - zm) @ b + ym


def balanced_acc(score, y):
    return 0.5 * ((score[y > 0] > 0).mean() + (score[y < 0] <= 0).mean())


def probes(data, folds=5, variants=VARIANTS):
    """Linear probes, always tested on images that were not used to fit them.

    frozen:    fitted on clean activations, applied to the degraded ones
               -> can the rule of the clean images still be used?
    refitted:  fitted and tested on the same kind of degraded activations
               -> is the information still there (linearly)?
    Returns image level results and the frozen cell-vs-background result per cell.
    """
    fold_of = np.random.default_rng(0).permutation(len(data)) % folds
    rows, cells = [], []
    for k, stage in enumerate(STAGES):
        F = {v: stack(data, v, k) for v in variants}
        _, img, kind, cell = F["clean"]
        for task, (pos, neg) in TASKS.items():
            use = (kind == pos) | (kind == neg)
            y = np.where(kind == pos, 1, -1).astype(np.float32)
            for f in range(folds):
                test_img = np.where(fold_of == f)[0]
                test = use & np.isin(img, test_img)
                train = use & ~np.isin(img, test_img)
                frozen = fit_ridge(F["clean"][0][train], y[train])
                for v in variants:
                    X = F[v][0]
                    refit = frozen if v == "clean" else fit_ridge(X[train], y[train])
                    for mode, model in (("frozen", frozen), ("refitted", refit)):
                        sc = np.full(len(y), np.nan, np.float32)
                        sc[test] = model(X[test])
                        for i in test_img:
                            m = test & (img == i)
                            rows.append({"stage": stage, "task": task, "variant": v, "mode": mode,
                                         "id": data[i]["id"], "acc": balanced_acc(sc[m], y[m])})
                        if task == "cell vs background":
                            m = test & (kind == 2)
                            g = pd.DataFrame({"i": img[m], "cell": cell[m] - 1, "hit": sc[m] > 0})
                            g = g.groupby(["i", "cell"])["hit"].mean().reset_index()
                            g["id"] = [data[i]["id"] for i in g["i"]]
                            cells.append(g.drop(columns="i").assign(stage=stage, variant=v, mode=mode))
    return pd.DataFrame(rows), pd.concat(cells, ignore_index=True)


def all_pairs(data, seed=0):
    """Size matched lost / kept pairs of all images."""
    rows = []
    for d in data:
        rng = np.random.default_rng(seed + d["id"])
        for bad in ("noise", "blur"):
            lost, kept = lost_and_kept(d["status"], bad)
            pairs = size_matched_pairs(d["area"], rng.permutation(lost), rng.permutation(kept))
            rows += [{"id": d["id"], "bad": bad, "lost": a, "kept": b} for a, b in pairs]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- interventions
def recovery(data, group="patch"):
    """heal:    share of the lost cells that are matched again
       corrupt: share of the lost cells that also get lost when the clean run gets degraded activations"""
    rows = []
    for d in data:
        for key, r in d[group].items():
            bad, direction, site = key
            lost, _ = lost_and_kept(d["status"], bad)
            hit = r["status"][lost] == "matched"
            share = np.nan if not len(lost) else (hit.mean() if direction == "heal" else 1 - hit.mean())
            lo, hi = d["ap"][bad], d["ap"]["clean"]
            rows.append({"id": d["id"], "bad": bad, "direction": direction, "site": site, "share": share,
                         "n_lost": len(lost), "ap": r["ap"], "ap_bad": lo, "ap_clean": hi})
    return pd.DataFrame(rows)


def relaxed(data):
    rows = []
    for d in data:
        for bad, res in d["relaxed"].items():
            lost, _ = lost_and_kept(d["status"], bad)
            for setting, r in res.items():
                rows.append({"id": d["id"], "bad": bad, "setting": setting, "ap": r["ap"],
                             "recovered": (r["status"][lost] == "matched").mean() if len(lost) else np.nan})
    return pd.DataFrame(rows)
