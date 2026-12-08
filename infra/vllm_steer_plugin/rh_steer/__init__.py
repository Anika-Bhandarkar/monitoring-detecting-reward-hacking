"""vLLM general plugin: residual-stream steering for Qwen3.5, configured by the RH_STEER_SPEC environment variable
(a spec.npz from acts/steer.py). Unset or empty: the plugin does nothing.

vLLM loads general plugins in every process it starts (API server, engine core, workers), before the model is
built, so the patch is in place before the profiling run and CUDA-graph capture. Run vLLM with
VLLM_WORKER_MULTIPROC_METHOD=spawn so every worker re-imports and re-patches cleanly.

How it hooks in: vLLM's Qwen3.5 decoder layer returns (hidden_states, residual) and defers the residual add to the
next layer's fused add+norm (or the final norm), so the residual stream after layer L is hidden_states + residual.
The patched forward changes hidden_states only:
    add:     hidden <- hidden + v                         (stream gains v at every token, prompt and output)
    ablate:  hidden <- hidden - ((hidden + residual) . u) u  (stream's component along unit u becomes 0)
Layer L here is the decoder layer with layer_idx L, whose output acts/extract.py reads as "layer L" in HF, so a
probe direction fitted at layer L is applied where it was measured.

Steering applies at every position, prompt included. Prefix caching stays correct because every request on a
server uses the same spec.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("rh_steer")

_ENTRIES: dict[int, list[tuple[str, object]]] = {}  # layer -> [(mode, np.ndarray)]
_DEVICE_CACHE: dict[tuple, object] = {}  # (layer, i, device, dtype) -> torch tensor
_LOGGED: set[int] = set()
_PATCHED: list[str] = []

# Decoder-layer classes to patch: the CUDA path in vLLM 0.34 uses vllm.models.qwen3_5.nvidia, other platforms
# vllm.model_executor.models.qwen3_5. Patching both is harmless; only the one in use runs.
TARGETS = (
    ("vllm.models.qwen3_5.nvidia.model", "Qwen3_5DecoderLayer"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5DecoderLayer"),
)


def load_spec(path: str) -> dict[int, list[tuple[str, object]]]:
    import numpy as np

    z = np.load(path, allow_pickle=False)
    out: dict[int, list] = {}
    for li, v, m in zip(z["layers"], z["vectors"], z["modes"]):
        m = str(m)
        if m not in ("add", "ablate"):
            raise ValueError(f"rh_steer: unknown mode {m!r} in {path}")
        v = np.asarray(v, dtype=np.float32)
        if m == "ablate":
            n = float(np.linalg.norm(v))
            if abs(n - 1.0) > 1e-3:
                raise ValueError(f"rh_steer: ablate vector at layer {li} has norm {n}, expected 1")
        out.setdefault(int(li), []).append((m, v))
    return out


def _tensor(layer: int, i: int, vec, like):
    import torch

    key = (layer, i, like.device, like.dtype)
    t = _DEVICE_CACHE.get(key)
    if t is None:
        if like.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("rh_steer: steering vector first needed during CUDA-graph capture; expected an "
                               "eager warm-up pass to create it")
        t = torch.as_tensor(vec, dtype=like.dtype, device=like.device)
        _DEVICE_CACHE[key] = t
    return t


def apply(layer: int, hidden, residual, entries=None):
    """The steering math on one layer's (hidden_states, residual). Returns the new hidden_states."""
    entries = _ENTRIES.get(layer) if entries is None else entries
    if not entries:
        return hidden
    for i, (mode, vec) in enumerate(entries):
        v = _tensor(layer, i, vec, hidden)
        if mode == "add":
            hidden = hidden + v
        else:
            x = hidden if residual is None else hidden + residual
            coef = x.float() @ v.float()  # [..., T]
            hidden = hidden - (coef.unsqueeze(-1) * v.float()).to(hidden.dtype)
    if layer not in _LOGGED:
        _LOGGED.add(layer)
        log.warning("rh_steer: layer %d active (%s)", layer, ", ".join(m for m, _ in entries))
    return hidden


def wrap(cls) -> None:
    orig = cls.forward
    if getattr(orig, "_rh_steer", False):
        return

    def forward(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        layer = getattr(self, "layer_idx", None)
        if layer is None or layer not in _ENTRIES:
            return out
        if getattr(self, "mlp_output_is_partial", False):
            raise RuntimeError("rh_steer: tensor-parallel partial outputs are not supported (use TP=1)")
        hidden, residual = out
        return apply(layer, hidden, residual), residual

    forward._rh_steer = True  # type: ignore[attr-defined]
    forward.__wrapped__ = orig  # type: ignore[attr-defined]
    cls.forward = forward


def install(path: str, targets=TARGETS) -> list[str]:
    import importlib

    _ENTRIES.clear()
    _ENTRIES.update(load_spec(path))
    patched = []
    for mod, name in targets:
        try:
            cls = getattr(importlib.import_module(mod), name)
        except Exception as e:  # module absent on this platform/version
            log.info("rh_steer: skip %s.%s (%s)", mod, name, e)
            continue
        wrap(cls)
        patched.append(f"{mod}.{name}")
    if not patched:
        raise RuntimeError(f"rh_steer: no Qwen3.5 decoder layer class found to patch (tried {targets})")
    _PATCHED[:] = patched
    log.warning("rh_steer: spec %s, layers %s, patched %s", path, sorted(_ENTRIES), patched)
    return patched


def register() -> None:
    path = os.environ.get("RH_STEER_SPEC", "").strip()
    if not path:
        return
    install(path)
