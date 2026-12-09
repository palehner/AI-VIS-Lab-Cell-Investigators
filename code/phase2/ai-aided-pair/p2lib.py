"""Shared code for Phase 2: open up Cellpose3 (cyto3) and look at its encoder.

The data loading, the augmentations and the cell classification are the same as in the
Phase 1 notebook, so that the results of the two phases can be compared directly.

Cellpose runs every tile of an image through `core._forward`. We replace only this function,
so normalisation, rescaling, tiling, flow dynamics and mask creation stay the original code.
With the replacement we can
  - record the activations of the four encoder stages            (Probe.record)
  - replace some of these activations with those of another run  (Probe.patch)
"""
import gzip
import os
import pickle

import numpy as np
import torch
from scipy import ndimage as ndi

from cellpose import core, denoise, models, transforms, utils

torch.backends.mkldnn.enabled = False  # same as in Phase 1 (crash on some image sizes)

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE1 = os.environ.get("PHASE1_DIR", os.path.join(HERE, "..", "phase1"))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)

N_IMAGES = 30
MIN_CELLS = 5
SEED = 0
BSIZE = 224
STAGES = ["enc1", "enc2", "enc3", "enc4"]  # stride 1, 2, 4, 8 / 32, 64, 128, 256 channels


# ---------------------------------------------------------------- Phase 1 code (unchanged)
def to_uint8(x):
    lo, hi = np.percentile(x, [0.5, 99.8])
    x = (x - lo) / max(hi - lo, 1e-6)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def relabel(masks):
    _, inverse = np.unique(masks, return_inverse=True)
    return inverse.reshape(masks.shape).astype(np.int32)


def load_samples(split="phase1"):
    """split="phase1": the 30 images of Phase 1. split="heldout": all images Phase 1 did not use."""
    path = os.path.join(PHASE1, "data", "cellpose", "test_poisson.npz")
    d = np.load(path, allow_pickle=True)["arr_0"].item()
    samples = []
    for i in np.random.default_rng(SEED).permutation(len(d["test_data"])):
        gt = d["masks_true"][i]
        if gt.max() < MIN_CELLS:
            continue
        gray = to_uint8(d["test_data"][i][0])
        samples.append({"id": int(i), "img": np.stack([gray] * 3, axis=-1), "gt": relabel(gt),
                        "diam": float(d["diam_test"][i])})
    return samples[:N_IMAGES] if split == "phase1" else samples[N_IMAGES:]


def augment(img, name, level=None, seed=0):
    x = img.astype(float)
    if name == "original":
        out = x
    elif name == "noise":
        rng = np.random.default_rng(seed)
        out = x + rng.normal(0, level, x.shape[:2] + (1,))
    elif name == "blur":
        out = ndi.gaussian_filter(x, sigma=(level, level, 0))
    else:
        raise ValueError(name)
    return np.clip(out, 0, 255).astype(np.uint8)


def classify_cells(gt, pred):
    n_gt, n_pred = gt.max(), pred.max()
    pred = pred.astype(np.int64)
    overlap = np.bincount(gt.ravel() * (n_pred + 1) + pred.ravel(),
                          minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)
    area_gt = overlap[1:].sum(axis=1)
    overlap = overlap[1:, 1:]
    area_pred = np.bincount(pred.ravel(), minlength=n_pred + 1)[1:]
    iou = overlap / np.maximum(area_gt[:, None] + area_pred[None, :] - overlap, 1)
    covers = overlap >= 0.5 * area_gt[:, None]
    inside = overlap >= 0.5 * area_pred[None, :]
    status = np.full(n_gt, "missed", dtype=object)
    status[inside.sum(axis=1) >= 2] = "split"
    status[(covers & (covers.sum(axis=0) >= 2)).any(axis=1)] = "merged"
    status[(iou > 0.5).any(axis=1)] = "matched"
    return status


def ap50(gt, pred):
    n_match = (classify_cells(gt, pred) == "matched").sum()
    return n_match / (gt.max() + pred.max() - n_match)


# ---------------------------------------------------------------- models and probe
CONDITIONS = {"original": ("original", None), "noise 50": ("noise", 50), "blur 4": ("blur", 4)}


class Probe:
    """Replaces core._forward for ONE network. Other networks run normally."""

    def __init__(self, net):
        self.net = net
        self.recording = None  # list of batches, each batch is a list of 4 stage tensors
        self.donor = None      # recording of another run on the same image
        self.sites = ()        # stages that are taken from the donor
        self.base = None       # recording of THIS input, saves running the encoder again
        self._batch = 0
        self._original = core._forward
        core._forward = self._forward

    def _forward(self, net, x):
        if net is not self.net:
            return self._original(net, x)
        net.eval()
        with torch.no_grad():
            xd = net.downsample(torch.from_numpy(x)) if self.base is None else list(self.base[self._batch])
            if self.recording is not None:
                self.recording.append([t.clone() for t in xd])
            style_source = xd[-1]
            if self.donor is not None:
                donor = self.donor[self._batch]
                xd = [donor[k] if STAGES[k] in self.sites else t for k, t in enumerate(xd)]
                if "style" in self.sites:
                    style_source = donor[-1]
            self._batch += 1
            style = net.make_style(style_source)
            y = net.output(net.upsample(style, xd))
        return y.numpy(), style.numpy()

    def run(self, fn, record=False, donor=None, sites=(), base=None):
        self.recording = [] if record else None
        self.donor, self.sites, self.base, self._batch = donor, tuple(sites), base, 0
        try:
            return fn(), self.recording
        finally:
            self.recording, self.donor, self.sites, self.base = None, None, (), None


_models = {}


def get_models():
    if not _models:
        seg = models.CellposeModel(gpu=False, model_type="cyto3")
        dn = denoise.DenoiseModel(gpu=False, model_type="denoise_cyto3")
        seg.net.mkldnn = dn.net.mkldnn = False
        _models.update(seg=seg, dn=dn, probe=Probe(seg.net))
    return _models["seg"], _models["dn"], _models["probe"]


def restore(s, img, model=None):
    """Restored image, exactly like CellposeDenoiseModel does it before the segmentation."""
    model = model or get_models()[1]
    return model.eval(img, diameter=s["diam"], channels=[0, 0])


def segment(s, img, record=False, donor=None, sites=(), base=None, **kwargs):
    """img: uint8 RGB image or the restored image (H, W, 1)."""
    seg, _, probe = get_models()
    (masks, flows, _), rec = probe.run(
        lambda: seg.eval(img, diameter=s["diam"], channels=[0, 0],
                         channel_axis=-1, **kwargs), record, donor, sites, base)
    return {"masks": masks.astype(np.int32), "dP": flows[1], "cellprob": flows[2], "stages": rec}


def masks_from_outputs(s, dP, cellprob, **kwargs):
    """Only the mask creation (no network), e.g. with other thresholds."""
    seg = get_models()[0]
    m = seg._compute_masks((1, *cellprob.shape, 2), dP[:, None], cellprob[None],
                           niter=1 / (30. / s["diam"]) * 200, **kwargs)
    return np.asarray(m).squeeze().astype(np.int32)


def network_tiles(s, arr, order=1):
    """Cut a full size (H, W) array into the same tiles as the network input (T, h, w)."""
    import cv2
    rsz = 30. / s["diam"]
    h, w = arr.shape
    H, W = int(h * rsz), int(w * rsz)
    interp = cv2.INTER_NEAREST if order == 0 else cv2.INTER_LINEAR
    a = cv2.resize(arr.astype(np.float32), (W, H), interpolation=interp)
    y1, y2, x1, x2 = transforms.get_pad_yx(H, W)
    a = np.pad(a, ((y1, y2), (x1, x2)))
    tiles, ysub, xsub, _, _ = transforms.make_tiles(a[None], bsize=BSIZE, augment=False, tile_overlap=0.1)
    tiles = tiles.reshape(-1, *tiles.shape[-2:])
    return tiles, ysub, xsub, a.shape


def cached(name, fn):
    path = os.path.join(CACHE, name + ".pkl.gz")
    if os.path.exists(path):
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    out = fn()
    with gzip.open(path + ".tmp", "wb", compresslevel=3) as f:
        pickle.dump(out, f)
    os.replace(path + ".tmp", path)
    return out


def phase1_masks(sample_id):
    with gzip.open(os.path.join(PHASE1, "cache", f"cellpose_{sample_id}.pkl.gz"), "rb") as f:
        return pickle.load(f)


def boundary_distance(gt):
    """Distance of every cell pixel to the edge of its own cell (touching cells are separated)."""
    edge = utils.masks_to_outlines(gt)
    return ndi.distance_transform_edt(~edge)
