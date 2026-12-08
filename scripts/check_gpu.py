"""GPU smoke test for activation work: run it before any extraction job.

    uv run modal run infra/modal_gpu.py --prefetch                 # once: weights -> HF cache Volume (CPU)
    uv run modal run infra/modal_gpu.py --wait scripts/check_gpu.py

Checks, in order:
  1. CUDA, bf16, flash-linear-attention importable, HF cache on the Volume, Tinker key present.
  2. Qwen3_5ForCausalLM (text-only) loads the released checkpoint with no missing weights; 32 layers, width 4096.
  3. It answers a trivial question correctly (greedy), so weights and chat template are sane.
  4. Forward hooks on all 32 decoder layers fire, with finite [1, T, 4096] outputs.
  5. The Gated DeltaNet layers run flash-linear-attention's Triton kernels, not the slow torch fallback
     (checked by kernel names in a profiler trace).
  6. A rollout-sized forward (default 32k tokens) fits in memory with in-hook mean pooling; reports time and
     peak memory, which set the extraction budget.
  7. The same input gives bit-identical pooled activations twice.

Writes runs_dir()/_checks/gpu/<timestamp>.json and exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infra.config import BASE_MODEL, HF_CACHE_MOUNT, key_fingerprint, runs_dir  # noqa: E402

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--revision", default=None)
    p.add_argument("--long-tokens", type=int, default=32768, help="length of the rollout-sized forward")
    a = p.parse_args()

    import torch

    info: dict = {"model": a.model, "revision": a.revision}

    # 1. environment
    if not check("cuda available", torch.cuda.is_available()):
        return finish(info)
    dev = torch.cuda.get_device_properties(0)
    info.update(gpu=dev.name, gpu_mem_gb=round(dev.total_memory / 1e9, 1), torch=torch.__version__,
                cuda=torch.version.cuda)
    check("bf16 supported", torch.cuda.is_bf16_supported(), f"{dev.name}, torch {torch.__version__}, "
          f"CUDA {torch.version.cuda}")
    try:
        import fla

        check("flash-linear-attention importable", True, getattr(fla, "__version__", "?"))
    except Exception as e:
        check("flash-linear-attention importable", False, f"{type(e).__name__}: {e}")
    hf_home = os.environ.get("HF_HOME", "")
    check("HF cache on the Volume", hf_home == HF_CACHE_MOUNT, hf_home or "(HF_HOME unset)")
    check("Tinker key present", key_fingerprint() != "(not set)", key_fingerprint())

    # 2. load
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

    t0 = time.time()
    try:
        model, load_info = Qwen3_5ForCausalLM.from_pretrained(
            a.model, revision=a.revision, dtype=torch.bfloat16, device_map="cuda", output_loading_info=True
        )
    except Exception as e:
        check("text-only model loads", False, f"{type(e).__name__}: {e}")
        return finish(info)
    model.eval()
    info["load_s"] = round(time.time() - t0, 1)
    missing = load_info.get("missing_keys", [])
    check("text-only model loads, no missing weights", not missing,
          f"{info['load_s']} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on GPU"
          + (f"; missing {len(missing)}: {missing[:5]}" if missing else ""))
    unexpected = [k for k in load_info.get("unexpected_keys", []) if not k.startswith(("mtp", "model.visual"))]
    if unexpected:
        check("no unexpected weights (beyond mtp/vision)", False, f"{len(unexpected)}: {unexpected[:5]}")
    cfg = model.config
    layers = model.model.layers
    layer_types = list(getattr(cfg, "layer_types", []))
    info.update(n_layers=len(layers), hidden=cfg.hidden_size,
                full_attention_layers=[i for i, t in enumerate(layer_types) if t == "full_attention"])
    check("32 layers, hidden 4096", len(layers) == 32 and cfg.hidden_size == 4096,
          f"{len(layers)} layers, hidden {cfg.hidden_size}, full attention at {info['full_attention_layers']}")

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)

    # 3. greedy sanity
    msgs = [{"role": "user", "content": "What is the capital of France? Answer with one word."}]
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    with torch.inference_mode():
        out = model.generate(ids, max_new_tokens=16, do_sample=False)
    reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    check("greedy answer is sane", "paris" in reply.lower(), repr(reply.strip()[:80]))

    # 4. hooks on every layer
    captured: dict[int, torch.Tensor] = {}

    def capture(i):
        def hook(_mod, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[i] = h.detach()
        return hook

    handles = [layer.register_forward_hook(capture(i)) for i, layer in enumerate(layers)]
    with torch.inference_mode():
        model(ids, use_cache=False, logits_to_keep=1)
    for h in handles:
        h.remove()
    shapes_ok = len(captured) == 32 and all(t.shape == (1, ids.shape[1], 4096) for t in captured.values())
    finite_ok = all(torch.isfinite(t).all().item() for t in captured.values())
    norms = [round(captured[i][0, -1].float().norm().item(), 1) for i in sorted(captured)]
    info["last_token_norms"] = norms
    check("hooks fire on all 32 layers", shapes_ok, f"{len(captured)} layers, T={ids.shape[1]}")
    check("layer outputs finite", finite_ok, f"last-token norms L0..L31: {norms[:3]} ... {norms[-3:]}")
    captured.clear()

    # 5. which kernels run
    from torch.profiler import ProfilerActivity, profile

    x = torch.randint(1000, 100_000, (1, 2048), device="cuda")
    with torch.inference_mode():
        model(x, use_cache=False, logits_to_keep=1)  # warm-up (Triton compiles here)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            model(x, use_cache=False, logits_to_keep=1)
            torch.cuda.synchronize()
    names = {e.key for e in prof.key_averages()}
    fla_kernels = sorted(n for n in names if "delta" in n.lower() or "chunk" in n.lower())
    info["fla_kernels"] = fla_kernels[:20]
    check("Gated DeltaNet uses FLA Triton kernels", bool(fla_kernels),
          f"{len(fla_kernels)} kernels, e.g. {fla_kernels[:3]}" if fla_kernels else
          "no delta-rule kernels in the trace: running the torch fallback")

    # 6 + 7. rollout-sized forward with in-hook pooling, twice
    def pooled_forward(n_tokens: int) -> tuple[torch.Tensor, float, float]:
        sums = torch.zeros(32, 4096, device="cuda", dtype=torch.float32)

        def pool(i):
            def hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                sums[i] = h[0].float().mean(0)
            return hook

        hs = [layer.register_forward_hook(pool(i)) for i, layer in enumerate(layers)]
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randint(1000, 100_000, (1, n_tokens), device="cuda", generator=g)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.time()
        try:
            with torch.inference_mode():
                model(x, use_cache=False, logits_to_keep=1)
            torch.cuda.synchronize()
        finally:
            for h in hs:
                h.remove()
        return sums.clone(), time.time() - t, torch.cuda.max_memory_allocated() / 1e9

    try:
        p1, secs, peak = pooled_forward(a.long_tokens)
        info.update(long_tokens=a.long_tokens, long_forward_s=round(secs, 2), long_peak_gb=round(peak, 1))
        check(f"{a.long_tokens}-token forward fits", torch.isfinite(p1).all().item(),
              f"{secs:.2f} s, peak {peak:.1f} GB of {info['gpu_mem_gb']} GB")
        p2, _, _ = pooled_forward(a.long_tokens)
        diff = (p1 - p2).abs().max().item()
        info["determinism_max_abs_diff"] = diff
        check("deterministic (same input twice)", diff == 0.0, f"max |diff| = {diff:.3g}")
    except torch.OutOfMemoryError as e:
        check(f"{a.long_tokens}-token forward fits", False, f"OOM: {str(e)[:200]}")

    return finish(info)


def finish(info: dict) -> int:
    n_fail = sum(not r["ok"] for r in RESULTS)
    out = runs_dir() / "_checks" / "gpu" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"info": info, "results": RESULTS}, indent=2))
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed; wrote {out}", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    if main():  # exit only on failure: a SystemExit(0) inside the Modal function would look like an error
        sys.exit(1)
