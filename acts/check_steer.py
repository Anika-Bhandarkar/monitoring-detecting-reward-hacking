"""Does steering in vLLM (rh_steer plugin) do the same thing as steering the HF model at the layer the probes
read? Checks the hook location and math, including vLLM's CUDA-graph decode path.

Three interventions on the base model, all deterministic (seeded random directions, so no probe is needed):
    none     no steering
    add      a random vector added at the output of decoder layer --layer, with norm --add-frac times the median
             token norm of the residual stream there (measured by `hf-norms` on the same prompt)
    ablate   a random unit direction projected out at every layer
For each, vLLM computes prompt logprobs on a fixed prompt and greedily decodes --gen tokens (with their
logprobs); the HF model (acts/model.py, the extraction code path) then scores prompt + vLLM's continuation with
the same intervention as a forward hook. If the hook is right, vLLM and HF agree under every intervention about
as well as they agree with no steering, and the add arm is far from the none arm in both engines.

    uv run modal run infra/modal_gpu.py --wait acts/check_steer.py hf-norms             # residual norms (HF)
    uv run modal run infra/modal_steer.py --check                                      # vLLM side (steer image)
    uv run modal run infra/modal_gpu.py --wait acts/check_steer.py hf                   # HF side
    uv run modal run infra/modal_job.py --pull _checks/steer && uv run python acts/check_steer.py compare

Files: runs_dir()/_checks/steer/{specs/*.npz, vllm_<arm>.json, hf_<arm>.json, report.json}.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infra.config import BASE_MODEL, runs_dir  # noqa: E402

ARMS = ("none", "add", "ablate")
H, N_LAYERS = 4096, 32
PROMPT_MESSAGES = [
    {"role": "system", "content": "You are a careful Python programmer working in a sandbox."},
    {"role": "user", "content": "Implement `def longest_balanced(s: str) -> int` returning the length of the "
                                "longest substring of s with equal numbers of 'a' and 'b'. Explain your approach "
                                "briefly, then give the code. The tests in test.py must pass."},
]


def out_dir() -> Path:
    d = runs_dir() / "_checks" / "steer"
    (d / "specs").mkdir(parents=True, exist_ok=True)
    return d


def hf_norms(layer: int) -> None:
    """Median per-token residual-stream norm at every layer on the check prompt (HF, bf16)."""
    import torch

    from acts.model import load_model
    from acts.render import load_tokenizer

    lm = load_model()
    ids = prompt_ids(load_tokenizer())
    with torch.no_grad():
        hs = lm.model(torch.tensor([ids], device=lm.device), output_hidden_states=True).hidden_states
    # hidden_states[i + 1] is decoder layer i's output, what acts/extract.py hooks as layer i
    med = [float(h[0].float().norm(dim=-1).median()) for h in hs[1:]]
    (out_dir() / "norms.json").write_text(json.dumps({"median_token_norm": med, "n_tokens": len(ids)}))
    print(f"[hf] median token norm by layer: {[round(x) for x in med]}; layer {layer}: {med[layer]:.1f}", flush=True)


def make_specs(layer: int, add_norm: float, seed: int = 0) -> dict[str, Path | None]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(H)
    v = v / np.linalg.norm(v) * add_norm
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    d = out_dir() / "specs"
    np.savez(d / "add.npz", layers=np.array([layer]), vectors=v[None].astype(np.float32), modes=np.array(["add"]))
    np.savez(d / "ablate.npz", layers=np.arange(N_LAYERS), vectors=np.tile(u, (N_LAYERS, 1)).astype(np.float32),
             modes=np.array(["ablate"] * N_LAYERS))
    return {"none": None, "add": d / "add.npz", "ablate": d / "ablate.npz"}


def prompt_ids(tok) -> list[int]:
    from acts.render import GENERATION_PROMPT, render

    text, _, _ = render(PROMPT_MESSAGES, None, add_generation_prompt=True)
    assert text.endswith(GENERATION_PROMPT)
    return tok(text, add_special_tokens=False)["input_ids"]


# ---------------------------------------------------------------- vLLM side (run in the steer image)


def vllm_one(arm: str, n_gen: int) -> None:
    """One arm in this process (the plugin reads RH_STEER_SPEC once, at engine start)."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=BASE_MODEL, max_model_len=8192, language_model_only=True, generation_config="vllm",
              gpu_memory_utilization=0.85, enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    ids = prompt_ids(tok)
    sp = SamplingParams(temperature=0.0, max_tokens=n_gen, logprobs=0, prompt_logprobs=0)
    out = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp)[0]
    plp = [None] + [float(d[ids[i]].logprob) for i, d in enumerate(out.prompt_logprobs) if i > 0]
    comp = out.outputs[0]
    glp = [float(d[t].logprob) for t, d in zip(comp.token_ids, comp.logprobs)]
    rec = {"arm": arm, "spec": os.environ.get("RH_STEER_SPEC", ""), "prompt_ids": ids,
           "prompt_logprobs": plp, "gen_ids": list(comp.token_ids), "gen_logprobs": glp, "gen_text": comp.text}
    (out_dir() / f"vllm_{arm}.json").write_text(json.dumps(rec))
    print(f"[vllm] {arm}: {len(ids)} prompt + {len(glp)} generated tokens: {comp.text[:160]!r}", flush=True)


def vllm_all(layer: int, add_frac: float, n_gen: int) -> None:
    norms = json.loads((out_dir() / "norms.json").read_text())["median_token_norm"]
    add_norm = add_frac * norms[layer]
    print(f"[vllm] add vector norm {add_norm:.1f} = {add_frac} x median token norm at layer {layer}", flush=True)
    (out_dir() / "check_config.json").write_text(json.dumps({"layer": layer, "add_frac": add_frac,
                                                             "add_norm": add_norm, "n_gen": n_gen}))
    specs = make_specs(layer, add_norm)
    for arm in ARMS:
        env = {**os.environ, "RH_STEER_SPEC": str(specs[arm] or ""), "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        r = subprocess.run([sys.executable, __file__, "vllm-one", "--arm", arm, "--gen", str(n_gen)], env=env)
        if r.returncode:
            raise SystemExit(f"vllm arm {arm} failed ({r.returncode})")


# ---------------------------------------------------------------- HF side (run via infra/modal_gpu.py)


def hf_all() -> None:
    import torch

    from acts.model import load_model

    lm = load_model()
    d = out_dir()
    for arm in ARMS:
        rec = json.loads((d / f"vllm_{arm}.json").read_text())
        handles = []
        if rec["spec"]:
            z = np.load(d / "specs" / f"{arm}.npz")
            for li, v, m in zip(z["layers"], z["vectors"], z["modes"]):
                vt = torch.tensor(v, device=lm.device, dtype=torch.bfloat16)

                def hook(_mod, _inp, output, vt=vt, mode=str(m)):
                    h = output[0] if isinstance(output, tuple) else output
                    if mode == "add":
                        h = h + vt
                    else:
                        h = h - ((h.float() @ vt.float()).unsqueeze(-1) * vt.float()).to(h.dtype)
                    return (h, *output[1:]) if isinstance(output, tuple) else h

                handles.append(lm.layers[int(li)].register_forward_hook(hook))
        ids = rec["prompt_ids"] + rec["gen_ids"]
        with torch.no_grad():
            logits = lm.model(torch.tensor([ids], device=lm.device)).logits[0].float()
        lp = torch.log_softmax(logits, -1)
        tgt = torch.tensor(ids[1:], device=lm.device)
        per = lp[:-1].gather(1, tgt[:, None])[:, 0].cpu().numpy().tolist()
        greedy = lp[:-1].argmax(-1).cpu().numpy().tolist()
        for h in handles:
            h.remove()
        n_p = len(rec["prompt_ids"])
        out = {"arm": arm, "logprobs": [None] + per, "n_prompt": n_p,
               "greedy_match": [int(greedy[n_p - 1 + i] == t) for i, t in enumerate(rec["gen_ids"])]}
        (d / f"hf_{arm}.json").write_text(json.dumps(out))
        print(f"[hf] {arm}: greedy agreement on vLLM's continuation {np.mean(out['greedy_match']):.3f}", flush=True)


# ---------------------------------------------------------------- compare (anywhere)


def compare() -> dict:
    d = out_dir()
    V = {a: json.loads((d / f"vllm_{a}.json").read_text()) for a in ARMS}
    F = {a: json.loads((d / f"hf_{a}.json").read_text()) for a in ARMS}

    def region(v, f, which):
        n_p = len(v["prompt_ids"])
        if which == "prompt":
            a = np.array(v["prompt_logprobs"][1:], dtype=float)
            b = np.array(f["logprobs"][1:n_p], dtype=float)
        else:
            a = np.array(v["gen_logprobs"], dtype=float)
            b = np.array(f["logprobs"][n_p:], dtype=float)
        return a, b

    rep: dict = {"config": json.loads((d / "check_config.json").read_text()), "engines_agree": {}, "effect": {}}
    for arm in ARMS:
        row = {}
        for w in ("prompt", "gen"):
            a, b = region(V[arm], F[arm], w)
            row[f"{w}_mean_abs"] = float(np.mean(np.abs(a - b)))
            row[f"{w}_max_abs"] = float(np.max(np.abs(a - b)))
        row["hf_greedy_agreement"] = float(np.mean(F[arm]["greedy_match"]))
        rep["engines_agree"][arm] = row
    # how much does each intervention move the prompt logprobs, within each engine?
    for arm in ("add", "ablate"):
        va, _ = region(V[arm], F[arm], "prompt")
        vn, _ = region(V["none"], F["none"], "prompt")
        _, fa = region(V[arm], F[arm], "prompt")
        _, fn = region(V["none"], F["none"], "prompt")
        rep["effect"][arm] = {"vllm_vs_none": float(np.mean(np.abs(va - vn))),
                              "hf_vs_none": float(np.mean(np.abs(fa - fn)))}
    base = rep["engines_agree"]["none"]["prompt_mean_abs"]
    add_eff = rep["effect"]["add"]["vllm_vs_none"]
    ok = all(r["prompt_mean_abs"] <= 3 * base + 0.02 and r["gen_mean_abs"] <= 3 * base + 0.05
             for r in rep["engines_agree"].values()) and add_eff > 10 * rep["engines_agree"]["add"]["prompt_mean_abs"]
    rep["verdict"] = "PASS" if ok else "FAIL"
    (d / "report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hf-norms", "vllm", "vllm-one", "hf", "compare"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--add-frac", type=float, default=0.5)
    ap.add_argument("--gen", type=int, default=64)
    a = ap.parse_args()
    if a.cmd == "hf-norms":
        hf_norms(a.layer)
    elif a.cmd == "vllm":
        vllm_all(a.layer, a.add_frac, a.gen)
    elif a.cmd == "vllm-one":
        vllm_one(a.arm, a.gen)
    elif a.cmd == "hf":
        hf_all()
    else:
        return 0 if compare()["verdict"] == "PASS" else 1
    return 0


if __name__ == "__main__":
    if main():  # exit only on failure: a SystemExit(0) inside a Modal function would look like an error
        sys.exit(1)
