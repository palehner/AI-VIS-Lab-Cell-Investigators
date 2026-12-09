import numpy as np
import torch
from dataclasses import dataclass
from degradation_analysis import AnalysisConfig, ModelRunner, Sample, build_sample

# Dataclasses

@dataclass(frozen=True)
class LayerSpec:
    model: str            # "dn" | "seg"
    layer: str            # see list_layers()
    capture: str = "output"   # "input" | "output" | "both

def list_layers(model) -> list[str]:
    """returns list all layer names of model"""
    return [name for name, _ in model.net.named_modules()]

@dataclass
class ProbeResult:
    sample: Sample
    m_raw: np.ndarray     # segmentation on the degraded image
    m_dn: np.ndarray      # segmentation on the denoised image
    dn_img: np.ndarray    # denoised image

# helper f
def _to_numpy(obj):
    """Copy tensors to numpy in case of in-place ReLUs that would overwrite the recorded values."""
    if isinstance(obj, torch.Tensor):
        if obj.is_mkldnn:
            obj = obj.to_dense()
        return obj.detach().to("cpu", copy=True).numpy()
    if isinstance(obj, (tuple, list)):
        return tuple(_to_numpy(o) for o in obj)
    return obj

def get_layer(model, name: str):
    """ get layer from model by name """
    try:
        return model.net.get_submodule(name)
    except AttributeError as e:
        raise ValueError(f"Unknown layer '{name}'. Use list_layers(model) to see valid names.") from e

class LayerProbeRunner(ModelRunner):
    """ModelRunner that additionally records input/output of the layers given in 'specs'."""
    COUNTER_TO_CLABEL = {'dn':['cyto','nucl'],'seg': ['denoised','raw']}

    def __init__(self, dn_model, seg_model, cfg: AnalysisConfig, specs: list[LayerSpec], batch_size = None):
        self.specs = list(specs)
        self._nets = {"dn": dn_model, "seg": seg_model}
        self._records: dict[tuple, list[dict]] = {}
        self._recording = False   # hooks only store while a probe run is active
        super().__init__(dn_model,seg_model, cfg, batch_size)
        self.list_mode = False   # list mode merges all passes into one eval() call
        self._handles = [self._attach_hook(s) for s in self.specs]
        self._counter = {'dn': 0, 'seg': 0}
        self._wrap_evals()

    # ---- hooks
    def _attach_hook(self, spec: LayerSpec):
        layer = get_layer(self._nets[spec.model], spec.layer)
        return layer.register_forward_hook(lambda module, args, output: self._store(spec, args, output))

    def _wrap_evals(self):
        self._counter = {'dn': 0, 'seg': 0}
        self._eval_depth = {'dn': 0, 'seg': 0}
        self._orig_evals = {}
        for key in ('dn', 'seg'):
            model = self._nets[key]
            orig = model.eval
            self._orig_evals[key] = orig
    
            def wrapped(*args, _orig=orig, _key=key, **kwargs):
                self._eval_depth[_key] += 1
                try:
                    return _orig(*args, **kwargs)
                finally:
                    self._eval_depth[_key] -= 1
                    if self._eval_depth[_key] == 0:   # outermost call only
                        self._counter[_key] += 1
    
            model.eval = wrapped

    def _post_hook(self):
        def make_hook(counter, key):
            def hook(module, args, output):
                counter[key] += 1  # returns None -> output stays unchanged
            return hook
            
        handles = []
        for key, model in self._nets.items():
            handles.append(model.net.register_forward_hook(make_hook(self._counter, key)))
        return handles

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove_hooks()

    def _reset(self):
        for k in self._counter:
            self._counter[k] = 0
        self._records = {}

    # --- store and record

    def _store(self, spec: LayerSpec, args: tuple, output):
        if not self._recording:
            return
        entry = {}
        if spec.capture in ("input", "both"):
            entry["input"] = _to_numpy(args[0] if len(args) == 1 else args)
        if spec.capture in ("output", "both"):
            entry["output"] = _to_numpy(output)
        key = (spec.model, spec.layer, self.COUNTER_TO_CLABEL[spec.model][self._counter[spec.model]])
        self._records.setdefault(key, []).append(entry)

    def _check_recorded(self):
        if not self._records:
            raise RuntimeError("No activations were recorded.")

    # --- overload run
            
    def run(self, samples: list[Sample]):
        self._reset()
        self._recording = True
        if len(samples) != 1:
            raise ValueError("Just one sample allowed.")
        return super().run(samples)

    def _run_single(self, img, diam, bs):
        """ clears partial records after a batch size retry """
        self._reset()
        self._recording = True
        try:
            return super()._run_single(img, diam, bs)
        finally:
            self._recording = False

    # --- run a probe
            
    def probe(self, img, mask, params = {}, seed = 0):
        """Degrade (img, mask) with `params` (same keys as Phase 1), run both models and record the layers."""
        sample = build_sample(img, mask, params, seed, self.cfg)
        if sample.skipped:
            raise RuntimeError(f"Sample skipped: {sample.skipped}")
        m_raw, m_dn, dn_img = (r[0] for r in self.run([sample]))
        self._check_recorded()
        return ProbeResult(sample, m_raw, m_dn, dn_img)

    # --- get records

    def records(self):
        """everything recorded by the last probe(): [(key, {capture: array}), ...]"""
        result = []
        for key, entries in sorted(self._records.items()):
            parts = {}
            for entry in entries:
                for capture, data in entry.items():
                    parts.setdefault(capture, []).append(data)
            merged = {c: np.concatenate(arrs, axis=0) for c, arrs in parts.items()}
            result.append((key, merged))
        return {k: v for k, v in result}