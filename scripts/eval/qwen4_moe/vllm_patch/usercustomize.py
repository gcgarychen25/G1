"""Auto-loaded by Python `site` (via PYTHONPATH) in vLLM MainProcess, EngineCore, and Worker_TP* processes.

Fixes upstream `humming 0.1.20` + `vllm` MoE loader bug where `HummingWeightSchema.get_tensors_attrs()`
omits `"scale_type": "group"` on `zero_point`, causing `routed_experts.py` to see `param.quant_method=None`
and raise `ValueError: quant method must be one of ['tensor', 'channel', 'group', 'block']`.
Uses a `sys.meta_path` import hook so both `import` and `importlib.import_module` are intercepted cleanly
with zero startup overhead when vLLM is not imported.
"""
from __future__ import annotations

import sys

_TARGETS = frozenset(
    {
        "vllm.model_executor.layers.quantization.humming",
        "humming.schema.humming",
    }
)


def _patch_loaded_module(fullname: str, module: object) -> None:
    if fullname == "vllm.model_executor.layers.quantization.humming":
        orig = getattr(module, "prepare_moe_param", None)
        if orig is not None and not getattr(orig, "_g1_zp_patched", False):
            def _patched_prepare_moe_param(tensor, name, extra_attrs):
                if name == "zero_point" and "scale_type" not in extra_attrs and "quant_method" not in extra_attrs:
                    extra_attrs = dict(extra_attrs)
                    extra_attrs["scale_type"] = "group"
                return orig(tensor, name, extra_attrs)

            _patched_prepare_moe_param._g1_zp_patched = True  # type: ignore[attr-defined]
            setattr(module, "prepare_moe_param", _patched_prepare_moe_param)
    elif fullname == "humming.schema.humming":
        cls = getattr(module, "HummingWeightSchema", None)
        orig_fn = getattr(cls, "get_tensors_attrs", None) if cls is not None else None
        if orig_fn is not None and not getattr(orig_fn, "_g1_zp_patched", False):
            def _patched_get_tensors_attrs(self, *args, **kwargs):
                meta = orig_fn(self, *args, **kwargs)
                zp = meta.get("zero_point")
                if isinstance(zp, dict):
                    ea = zp.setdefault("extra_attrs", {})
                    if "scale_type" not in ea:
                        ea["scale_type"] = "group" if getattr(self, "weight_scale_group_size", 0) > 0 else "channel"
                return meta

            _patched_get_tensors_attrs._g1_zp_patched = True  # type: ignore[attr-defined]
            cls.get_tensors_attrs = _patched_get_tensors_attrs


class _G1HummingPatchLoader:
    def __init__(self, fullname: str, orig_loader: object) -> None:
        self._fullname = fullname
        self._orig = orig_loader

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module) -> None:
        self._orig.exec_module(module)
        _patch_loaded_module(self._fullname, module)


class _G1HummingPatchFinder:
    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS or self._in_find:
            return None
        self._in_find = True
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _G1HummingPatchLoader(fullname, spec.loader)
                        return spec
        finally:
            self._in_find = False
        return None


for _t in _TARGETS:
    if _t in sys.modules:
        _patch_loaded_module(_t, sys.modules[_t])

if not any(isinstance(f, _G1HummingPatchFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _G1HummingPatchFinder())
