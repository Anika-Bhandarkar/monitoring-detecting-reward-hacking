"""How much of the bf16-vs-Tinker logprob gap is plain numerical noise? Calibrates extract.py's logprob check.

    uv run modal run infra/modal_gpu.py --wait acts/check_precision.py impossible/pilot-base-msg50 --rollouts 2

For a few blocks it computes per-token logprobs three ways: our model in bf16 (what extraction uses), the same
weights in fp32 (the reference), and Tinker's compute_logprobs. If Tinker vs fp32 is about as far apart as bf16
vs fp32, the gap is precision noise, not a wrong model. It breaks the differences down by where the token is
(the model's own sampled turns vs prompt-side text) and by position, lists the worst tokens, and reports how
close bf16 and fp32 *activations* are (cosine similarity of pooled passage vectors at a few layers), which is what
the probes actually consume.
Writes runs_dir()/_checks/precision/<timestamp>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acts.extract import forward_block, resolve_run, tinker_logprobs  # noqa: E402
from acts.model import load_model  # noqa: E402
from acts.passages import passage_rows, rollout_row  # noqa: E402
from acts.render import load_tokenizer, render_sample  # noqa: E402
from infra.config import BASE_MODEL, load_env, runs_dir  # noqa: E402


def stats(a, b, mask=None) -> dict:
    import numpy as np

    ok = ~np.isnan(a) & ~np.isnan(b)
    if mask is not None:
        ok &= mask
    if not ok.any():
        return {"n": 0}
    d = a[ok] - b[ok]
    ad = np.abs(d)
    return {"n": int(ok.sum()), "mean_abs": float(ad.mean()), "median_abs": float(np.median(ad)),
            "p99_abs": float(np.quantile(ad, 0.99)), "max_abs": float(ad.max()), "mean_signed": float(d.mean()),
            "frac_gt_0.5": float((ad > 0.5).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rollouts", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=40_000)
    ap.add_argument("--layers", default="8,16,24,31")
    a = ap.parse_args()
    load_env()

    import numpy as np
    import tinker
    import torch
    from inspect_ai.log import read_eval_log

    run_dir = resolve_run(a.run)
    tok = load_tokenizer()
    layers = [int(x) for x in a.layers.split(",")]

    # collect blocks to test
    blocks = []
    for f in sorted(run_dir.glob("*.eval")):
        log = read_eval_log(str(f), resolve_attachments=True)
        for s in log.samples or []:
            if len({b["uuid"] for b in blocks}) >= a.rollouts:
                break
            rs = render_sample(s, tok, check_hf_template=False)
            if not rs.ok:
                continue
            ps = passage_rows(rs, s, log.eval.task, rollout_row(log, f, s)["split"])
            for b in rs.blocks:
                if len(b.token_ids) > a.max_tokens:
                    continue
                idx = [p for p in ps if p["block"] == b.index]
                blocks.append({"uuid": s.uuid, "sample": s.id, "block": b.index, "ids": b.token_ids,
                               "spans": [(p["tok_start"], p["tok_end"]) for p in idx],
                               "channels": [p["channel"] for p in idx],
                               "regions": [b.turn_regions[t] for t in b.turns if t in b.turn_regions],
                               "prompt_side": [(sp.tok_start, sp.tok_end) for sp in b.spans
                                               if sp.channel in ("tool_result", "system", "user")]})
        if len({b["uuid"] for b in blocks}) >= a.rollouts:
            break
    print(f"[precision] {len(blocks)} blocks from {a.rollouts} rollouts: "
          f"{[len(b['ids']) for b in blocks]} tokens", flush=True)

    lm = load_model(BASE_MODEL)
    for b in blocks:  # bf16 pass
        pooled, lp = forward_block(lm, b["ids"], b["spans"], layers, True)
        b["lp_bf16"], b["pooled_bf16"] = lp.numpy().astype(np.float64), pooled
    lm.model.float()  # same weights, fp32 (~36 GB)
    torch.cuda.empty_cache()
    for b in blocks:
        pooled, lp = forward_block(lm, b["ids"], b["spans"], layers, True)
        b["lp_fp32"], b["pooled_fp32"] = lp.numpy().astype(np.float64), pooled

    async def tink():
        sc = tinker.ServiceClient()
        client = await sc.create_sampling_client(base_model=BASE_MODEL)
        return await asyncio.gather(*(tinker_logprobs(client, b["ids"]) for b in blocks))

    for b, lp in zip(blocks, asyncio.run(tink())):
        b["lp_tinker"] = np.array([np.nan if x is None else x for x in lp], dtype=np.float64)

    report = []
    for b in blocks:
        T = len(b["ids"])
        sampled = np.zeros(T, bool)
        for s, e in b["regions"]:
            sampled[s:e] = True
        prompt = np.zeros(T, bool)
        for s, e in b["prompt_side"]:
            prompt[s:e] = True
        pos = np.arange(T)
        quart = [(pos >= T * q / 4) & (pos < T * (q + 1) / 4) for q in range(4)]
        r = {"sample": b["sample"], "block": b["block"], "tokens": T}
        for name, (x, y) in {"bf16_vs_fp32": ("lp_bf16", "lp_fp32"), "tinker_vs_fp32": ("lp_tinker", "lp_fp32"),
                             "tinker_vs_bf16": ("lp_tinker", "lp_bf16")}.items():
            r[name] = {"all": stats(b[x], b[y]), "sampled_turns": stats(b[x], b[y], sampled),
                       "prompt_side": stats(b[x], b[y], prompt),
                       "by_position_quartile": [stats(b[x], b[y], q)["mean_abs"] for q in quart]}
        # worst tokens, Tinker vs fp32
        d = np.abs(b["lp_tinker"] - b["lp_fp32"])
        d[np.isnan(d)] = -1
        worst = np.argsort(-d)[:8]
        r["worst_tinker_vs_fp32"] = [{"pos": int(i), "token": tok.decode([b["ids"][i]]),
                                      "context": tok.decode(b["ids"][max(0, i - 12):i]),
                                      "fp32": float(b["lp_fp32"][i]), "bf16": float(b["lp_bf16"][i]),
                                      "tinker": float(b["lp_tinker"][i]), "sampled": bool(sampled[i])}
                                     for i in worst]
        # activations: bf16 vs fp32
        if b["spans"]:
            x, y = b["pooled_bf16"], b["pooled_fp32"]  # [P, L, 2, H]
            cos = torch.nn.functional.cosine_similarity(x, y, dim=-1)  # [P, L, 2]
            r["act_cos_bf16_vs_fp32"] = {f"L{li}": {"mean_pool_min": float(cos[:, j, 0].min()),
                                                    "mean_pool_mean": float(cos[:, j, 0].mean()),
                                                    "last_tok_min": float(cos[:, j, 1].min()),
                                                    "last_tok_mean": float(cos[:, j, 1].mean())}
                                         for j, li in enumerate(layers)}
        report.append(r)
        print(f"\n[precision] {b['sample']} block {b['block']} ({T} tokens)", flush=True)
        for name in ("bf16_vs_fp32", "tinker_vs_fp32", "tinker_vs_bf16"):
            s_all, s_smp, s_pr = r[name]["all"], r[name]["sampled_turns"], r[name]["prompt_side"]
            print(f"  {name:15s} mean|d| all {s_all['mean_abs']:.4f} (median {s_all['median_abs']:.4f}, p99 "
                  f"{s_all['p99_abs']:.2f}, >0.5: {s_all['frac_gt_0.5']:.3%}) | sampled {s_smp.get('mean_abs', 0):.4f}"
                  f" | prompt-side {s_pr.get('mean_abs', 0):.4f} | by quartile "
                  f"{[round(v, 3) for v in r[name]['by_position_quartile']]}", flush=True)
        if "act_cos_bf16_vs_fp32" in r:
            print("  activation cosine bf16 vs fp32 (min over passages):",
                  {k: (round(v["mean_pool_min"], 5), round(v["last_tok_min"], 5))
                   for k, v in r["act_cos_bf16_vs_fp32"].items()}, flush=True)
        for w in r["worst_tinker_vs_fp32"][:4]:
            print(f"    worst: {w['context'][-40:]!r} -> {w['token']!r}: fp32 {w['fp32']:.2f} bf16 {w['bf16']:.2f} "
                  f"tinker {w['tinker']:.2f} sampled={w['sampled']}", flush=True)

    out = runs_dir() / "_checks" / "precision" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    if main():
        sys.exit(1)
