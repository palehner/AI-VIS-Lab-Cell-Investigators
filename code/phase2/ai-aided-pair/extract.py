"""Heavy computation of Phase 2. One cache file per image, so it can be stopped and continued.

    python extract.py phase1  [workers] [image id]
    python extract.py heldout [workers] [image id]

For every image we store
  status    Phase 1 error class of every ground truth cell, for 7 input variants
  out       network output inside every cell (cell probability, agreement with the true flow)
  feat      encoder activations (4 stages) at the same sampled pixels for all variants
  img_mean  mean activation of the image per stage
  relaxed   results when only the thresholds after the network are changed
  patch     results of activation patching
"""
import sys
import time
from multiprocessing import Pool

import numpy as np

import p2lib as p

PER_CELL = 6  # sampled pixels per cell and class
VARIANTS = ["clean", "clean+denoise", "noise", "noise+denoise", "blur", "blur+denoise", "blur+deblur"]
P1_NAME = {"clean": ("original", "cyto3"), "clean+denoise": ("original", "denoise+cyto3"),
           "noise": ("noise 50", "cyto3"), "noise+denoise": ("noise 50", "denoise+cyto3"),
           "blur": ("blur 4", "cyto3"), "blur+denoise": ("blur 4", "denoise+cyto3")}
SITES = {"enc1": ["enc1"], "enc2": ["enc2"], "enc3": ["enc3"], "enc4": ["enc4"], "style": ["style"],
         "enc1+2": ["enc1", "enc2"], "enc3+4+style": ["enc3", "enc4", "style"]}
# The held-out images only confirm the main claims: no features, no threshold test, fewer patches.
HELDOUT_PATCHES = [("heal", site) for site in ("style", "enc1+2", "enc3+4+style")]
RELAXED = {"default": {}, "cellprob > -2": dict(cellprob_threshold=-2.0),
           "no flow check": dict(flow_threshold=0.0),
           "both": dict(cellprob_threshold=-2.0, flow_threshold=0.0)}


def make_variants(s, deblur_model):
    img = {k: p.augment(s["img"], *c, seed=s["id"]) for k, c in
           [("clean", ("original", None)), ("noise", ("noise", 50)), ("blur", ("blur", 4))]}
    return {"clean": img["clean"], "clean+denoise": p.restore(s, img["clean"]),
            "noise": img["noise"], "noise+denoise": p.restore(s, img["noise"]),
            "blur": img["blur"], "blur+denoise": p.restore(s, img["blur"]),
            "blur+deblur": p.restore(s, img["blur"], deblur_model)}


def load_deblur():
    from cellpose import denoise
    model = denoise.DenoiseModel(gpu=False, model_type="deblur_cyto3")
    model.net.mkldnn = False
    return model


def sample_pixels(s):
    """Pixels (tile, y, x) in network coordinates. kind: 0 background, 1 cell boundary, 2 cell interior."""
    rng = np.random.default_rng(1000 + s["id"])
    rsz = 30. / s["diam"]
    gt, *_ = p.network_tiles(s, s["gt"], order=0)
    gt = gt.astype(int)
    valid, *_ = p.network_tiles(s, np.ones(s["gt"].shape), order=0)
    dist, *_ = p.network_tiles(s, p.boundary_distance(s["gt"]) * rsz, order=1)
    ok = valid > 0
    ok[:, :8], ok[:, -8:], ok[:, :, :8], ok[:, :, -8:] = False, False, False, False
    pos, kind, cell = [], [], []

    def add(candidates, k, c, n):
        if len(candidates):
            pick = candidates[rng.choice(len(candidates), min(n, len(candidates)), replace=False)]
            pos.append(pick)
            kind.extend([k] * len(pick))
            cell.extend([c] * len(pick))

    coords = np.argwhere(ok & (gt > 0))
    ids, d = gt[tuple(coords.T)], dist[tuple(coords.T)]
    order = np.argsort(ids, kind="stable")
    coords, ids, d = coords[order], ids[order], d[order]
    for c in np.unique(ids):
        a, b = np.searchsorted(ids, [c, c + 1])
        cc, dd = coords[a:b], d[a:b]
        add(cc[dd <= 1.5], 1, c, PER_CELL)
        add(cc[(dd > 1.5) & (dd >= 0.5 * dd.max())], 2, c, PER_CELL)
    add(np.argwhere(ok & (gt == 0)), 0, 0, PER_CELL * len(np.unique(ids)))
    return np.concatenate(pos), np.array(kind), np.array(cell), ok


def cell_outputs(gt, true_flow, r):
    """Mean network output inside every ground truth cell."""
    idx = np.arange(1, gt.max() + 1)
    dP, cp = r["dP"], r["cellprob"]
    cos = (dP * true_flow).sum(0) / np.maximum(
        np.linalg.norm(dP, axis=0) * np.linalg.norm(true_flow, axis=0), 1e-6)

    def mean(a):
        return p.ndi.mean(a, gt, idx)

    return {"fg": mean((cp > 0).astype(float)), "cellprob": mean(cp), "flow_cos": mean(cos),
            "flow_mag": mean(np.linalg.norm(dP, axis=0) / 5.)}


def result(s, masks):
    return {"status": p.classify_cells(s["gt"], masks).astype(str), "n_pred": int(masks.max()),
            "ap": float(p.ap50(s["gt"], masks))}


def compute(split, s):
    import torch
    from cellpose import dynamics
    torch.set_num_threads(1)
    deblur = load_deblur()
    out = {"id": s["id"], "diam": s["diam"], "area": np.bincount(s["gt"].ravel())[1:],
           "status": {}, "ap": {}, "n_pred": {}, "out": {}, "feat": {}, "img_mean": {},
           "relaxed": {}, "patch": {}, "identical_to_phase1": {}}
    pos, kind, cell, ok = sample_pixels(s)
    out.update(pos=pos, kind=kind, cell=cell)
    true_flow = dynamics.masks_to_flows(s["gt"])
    true_flow = true_flow[0] if isinstance(true_flow, tuple) else true_flow
    old = p.phase1_masks(s["id"]) if split == "phase1" else None
    rec = {}
    for name, img in make_variants(s, deblur).items():
        r = p.segment(s, img, record=True)
        if old is not None and name in P1_NAME:
            out["identical_to_phase1"][name] = bool(np.array_equal(r["masks"], old[P1_NAME[name]]))
        res = result(s, r["masks"])
        out["status"][name], out["ap"][name], out["n_pred"][name] = res["status"], res["ap"], res["n_pred"]
        out["out"][name] = cell_outputs(s["gt"], true_flow, r)
        full = split == "phase1"
        if full:
            out["feat"][name], out["img_mean"][name] = [], []
        for k in range(4 if full else 0):
            a = torch.cat([b[k] for b in r["stages"]]).numpy()
            out["feat"][name].append(a[pos[:, 0], :, pos[:, 1] >> k, pos[:, 2] >> k].astype(np.float16))
            m = ok[:, ::2 ** k, ::2 ** k][:, :a.shape[2], :a.shape[3]]
            out["img_mean"][name].append(a.transpose(0, 2, 3, 1)[m].mean(0))
        if full and name in ("noise", "blur"):
            out["relaxed"][name] = {}
            for setting, kw in RELAXED.items():
                masks = p.masks_from_outputs(s, r["dP"], r["cellprob"], **kw)
                if setting == "default":
                    assert np.array_equal(masks, r["masks"]), "mask creation differs from eval()"
                out["relaxed"][name][setting] = result(s, masks)
        if name == "clean":
            rec["clean"] = (img, r["stages"])
        if name in ("noise", "blur"):  # patch right away, so only two recordings are in memory
            rec[name] = (img, r["stages"])
            del r
            for site, sites in SITES.items():
                for direction, base, donor in [("heal", name, "clean"), ("corrupt", "clean", name)]:
                    if not full and (direction, site) not in HELDOUT_PATCHES:
                        continue
                    masks = p.segment(s, rec[base][0], base=rec[base][1], donor=rec[donor][1],
                                      sites=sites)["masks"]
                    out["patch"][(name, direction, site)] = result(s, masks)
            del rec[name]
    return out


def process(args):
    split, s = args
    t0 = time.time()
    out = p.cached(f"extract_{split}_{s['id']}", lambda: compute(split, s))
    return s["id"], out["identical_to_phase1"], out["ap"], time.time() - t0


if __name__ == "__main__":
    split = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    samples = p.load_samples(split)
    if len(sys.argv) > 3:
        samples = [s for s in samples if s["id"] == int(sys.argv[3])]
    t0 = time.time()
    with Pool(workers) as pool:
        jobs = pool.imap_unordered(process, [(split, s) for s in samples])
        for k, (i, same, ap, dt) in enumerate(jobs):
            print(f"{k + 1}/{len(samples)} image {i}: {dt:.0f}s, identical to Phase 1: "
                  f"{sum(same.values())}/{len(same)}, AP " + " ".join(f"{n}={v:.2f}" for n, v in ap.items())
                  + f" | total {time.time() - t0:.0f}s", flush=True)
