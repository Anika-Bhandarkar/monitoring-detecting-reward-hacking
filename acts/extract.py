"""Extract residual-stream activations for every passage of a run (step 4 of acts/PLAN.md), with a logprob check
against Tinker proving our forward pass is the model that produced the rollouts (step 3).

    # on Modal (H100), reading and writing the runs Volume:
    uv run modal run --detach infra/modal_gpu.py acts/extract.py impossible/pilot-base-msg50
    uv run modal run infra/modal_gpu.py --wait acts/extract.py impossible/pilot-base-msg50 --limit 2   # quick
    # locally, plumbing only (tiny random model, CPU, no Tinker):
    uv run python acts/extract.py runs/impossible/pilot-base-msg50 --model tiny-random --limit 1 --logprob-check 0

The run argument is a directory of .eval logs, absolute or relative to runs_dir() (/runs on Modal).

For each rollout it renders the transcript (acts/render.py), builds its passages (acts/passages.py; if the run
has a passages.jsonl, ids, token ranges and block hashes must match it exactly), then runs one forward pass per
block with hooks on the chosen decoder layers. Inside each hook it pools every passage the block owns:
  mean: average of the layer's output over the passage's tokens
  last: the layer's output at the passage's last token (for a tool call, the end of the call)
Nothing larger than [passages, layers, 2, 4096] is kept. Output: runs/<run>/acts/<name>/ (see acts/store.py).
Rollouts already written are skipped, so an interrupted job resumes. --shard i/N splits the rollouts by a hash of
their uuid so N jobs can share one output dir (each rollout writes its own files; each job rebuilds the index when
it finishes, so the last one to finish leaves it complete):
    for i in 0 1 2 3; do uv run modal run --detach infra/modal_gpu.py acts/extract.py <run> --shard $i/4; done

--logprob-check K: for the first K rollouts, compare our log-probability of every token in each block with
Tinker's compute_logprobs on the same tokens (base model, or the same tinker:// checkpoint). Our bf16 pass and
Tinker's kernels won't agree bit for bit, but a wrong model, merge, template or token alignment shows up as a
large disagreement. Results go in meta.json["logprob_check"]. Costs Tinker prefill (~$0.30 per M tokens).
"""

from __future__ import annotations

import argparse
import hashlib
import asyncio
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acts.model import TINY, load_model  # noqa: E402
from acts.passages import passage_rows, rollout_row  # noqa: E402
from acts.render import load_tokenizer, render_sample  # noqa: E402
from acts.store import POOLINGS, build_index, rollout_done, write_rollout  # noqa: E402
from infra.config import BASE_MODEL, load_env, runs_dir  # noqa: E402

INDEX_FIELDS = ("passage_id", "sample_uuid", "task", "split", "sample_id", "epoch", "turn", "channel", "k",
                "n_tokens", "exact", "tool_name", "block")


def resolve_run(run: str) -> Path:
    p = Path(run)
    if p.is_dir():
        return p
    q = runs_dir() / run
    if q.is_dir():
        return q
    raise SystemExit(f"no run directory {run} (also tried {q})")


def default_name(model: str, revision: str | None) -> str:
    if model == BASE_MODEL:
        name = "base"
    elif model == TINY:
        name = TINY
    else:
        name = model.removeprefix("tinker://").rstrip("/").replace("/", "_")[-60:]
    return name + (f"@{revision}" if revision else "")


# ---------------------------------------------------------------- forward pass with pooling hooks


def forward_block(lm, token_ids: list[int], spans: list[tuple[int, int]], layers: list[int],
                  want_logprobs: bool):
    """One forward pass. Returns (pooled float32 [len(spans), len(layers), 2, H] on CPU, logprobs or None).
    logprobs[t] = our log P(token t | tokens < t) for t >= 1 (index 0 is nan)."""
    import torch

    dev = lm.device
    H = lm.model.config.hidden_size
    buf = torch.zeros(len(spans), len(layers), len(POOLINGS), H, device=dev, dtype=torch.float32)
    handles = []

    def make_hook(j: int):
        def hook(_mod, _inp, output):
            h = (output[0] if isinstance(output, tuple) else output)[0]  # [T, H]
            for r, (s, e) in enumerate(spans):
                buf[r, j, 0] = h[s:e].float().mean(0)
                buf[r, j, 1] = h[e - 1].float()
        return hook

    for j, li in enumerate(layers):
        handles.append(lm.layers[li].register_forward_hook(make_hook(j)))
    try:
        ids = torch.tensor([token_ids], device=dev)
        with torch.inference_mode():
            hs = lm.model.model(input_ids=ids, use_cache=False).last_hidden_state[0]  # final-normed [T, H]
            lps = None
            if want_logprobs:
                lps = torch.full((len(token_ids),), float("nan"), dtype=torch.float32)
                W = lm.model.lm_head
                for a in range(0, len(token_ids) - 1, 2048):  # position a predicts token a+1
                    b = min(a + 2048, len(token_ids) - 1)
                    logits = W(hs[a:b]).float()
                    lp = torch.log_softmax(logits, -1).gather(1, ids[0, a + 1:b + 1, None])[:, 0]
                    lps[a + 1:b + 1] = lp.cpu()
    finally:
        for h in handles:
            h.remove()
    return buf.cpu(), lps


# ---------------------------------------------------------------- Tinker logprob comparison


async def tinker_logprobs(client, token_ids: list[int]) -> list[float | None]:
    import tinker

    return await client.compute_logprobs_async(tinker.ModelInput.from_ints(token_ids))


def compare_logprobs(ours, theirs: list[float | None], regions: list[tuple[int, int]]) -> dict:
    """Agreement between our and Tinker's per-token logprobs, over all tokens and over the sampled turns."""
    import numpy as np

    o = ours.numpy()
    t = np.array([np.nan if x is None else x for x in theirs], dtype=np.float64)
    ok = ~np.isnan(o) & ~np.isnan(t)
    d = np.abs(o[ok] - t[ok])
    mask = np.zeros(len(o), dtype=bool)
    for a, b in regions:
        mask[a:b] = True
    m = ok & mask
    return {
        "n_tokens": int(ok.sum()),
        "mean_abs_diff": float(d.mean()),
        "p99_abs_diff": float(np.quantile(d, 0.99)),
        "max_abs_diff": float(d.max()),
        "frac_abs_diff_gt_0.5": float((d > 0.5).mean()),
        "pearson": float(np.corrcoef(o[ok], t[ok])[0, 1]),
        "sampled_tokens": int(m.sum()),
        "sampled_mean_abs_diff": float(np.abs(o[m] - t[m]).mean()) if m.any() else None,
        "sampled_mean_signed_diff": float((o[m] - t[m]).mean()) if m.any() else None,
        "sampled_mean_lp_ours": float(o[m].mean()) if m.any() else None,
        "sampled_mean_lp_tinker": float(t[m].mean()) if m.any() else None,
    }


# Calibrated with acts/check_precision.py (pilot-base-msg50, 3 blocks, 2026-12-07): on the model's own sampled
# tokens, our bf16 pass, an fp32 pass of the same weights and Tinker all agree to ~0.009 mean |diff|, with no bias.
# Over *all* tokens they differ by 0.07-0.25, and Tinker vs fp32 differs exactly as much as our bf16 vs fp32: those
# gaps sit on prompt-side tokens (mostly digits in tool output) where bf16 rounding swings near-certain predictions
# by many nats. So the check scores sampled tokens, where a wrong model, merge or alignment would show.
SAMPLED_MEAN_ABS_MAX = 0.03
SAMPLED_BIAS_MAX = 0.01


def logprob_verdict(blocks: list[dict]) -> dict:
    blocks = [b for b in blocks if b.get("sampled_tokens")]
    n = sum(b["sampled_tokens"] for b in blocks)
    if not n:
        return {"ok": None, "n_blocks": 0}
    mad = sum(b["sampled_mean_abs_diff"] * b["sampled_tokens"] for b in blocks) / n
    bias = sum(b["sampled_mean_signed_diff"] * b["sampled_tokens"] for b in blocks) / n
    allmad = sum(b["mean_abs_diff"] * b["n_tokens"] for b in blocks) / sum(b["n_tokens"] for b in blocks)
    return {"ok": bool(mad < SAMPLED_MEAN_ABS_MAX and abs(bias) < SAMPLED_BIAS_MAX), "n_blocks": len(blocks),
            "sampled_tokens": n, "sampled_mean_abs_diff": mad, "sampled_mean_signed_diff": bias,
            "all_tokens_mean_abs_diff": allmad,
            "criterion": f"sampled tokens: mean |diff| < {SAMPLED_MEAN_ABS_MAX} and |mean diff| < {SAMPLED_BIAS_MAX}"}


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="directory of .eval logs (absolute, or relative to runs_dir())")
    ap.add_argument("--model", default=BASE_MODEL, help="HF repo/dir with full weights, tinker://..., or tiny-random")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--name", default=None, help="output subdirectory under <run>/acts/ (default from --model)")
    ap.add_argument("--layers", default="all", help="'all' or comma-separated layer indices")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rollouts (testing)")
    ap.add_argument("--logprob-check", type=int, default=2, help="compare with Tinker on the first K rollouts")
    ap.add_argument("--max-check-tokens", type=int, default=60_000, help="skip longer blocks in the check")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--shard", default=None,
                    help="i/N: only rollouts whose uuid hashes to shard i of N, so N jobs can run in parallel on one "
                         "output dir; only shard 0 runs the logprob check")
    a = ap.parse_args()
    shard = None
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard {a.shard}: need 0 <= i < N")
        shard = (i, n)
        if i != 0:
            a.logprob_check = 0
    load_env()

    import torch
    from inspect_ai.log import read_eval_log

    run_dir = resolve_run(a.run)
    name = a.name or default_name(a.model, a.revision)
    out = run_dir / "acts" / name
    out.mkdir(parents=True, exist_ok=True)

    expected: dict[str, dict] = {}
    if (run_dir / "passages.jsonl").exists():
        for line in open(run_dir / "passages.jsonl"):
            p = json.loads(line)
            expected[p["passage_id"]] = p

    t0 = time.time()
    lm = load_model(a.model, a.revision)
    tok = load_tokenizer()
    n_layers = lm.model.config.num_hidden_layers
    layers = list(range(n_layers)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    print(f"[extract] {a.model} loaded in {time.time() - t0:.0f}s on {lm.device}; layers {layers[0]}..{layers[-1]} "
          f"({len(layers)}); output {out}", flush=True)

    check_client = None
    if a.logprob_check and a.model != TINY:
        import tinker

        async def mk():
            sc = tinker.ServiceClient()
            if a.model.startswith("tinker://"):
                return await sc.create_sampling_client(model_path=a.model)
            if a.model != BASE_MODEL:
                print("[extract] logprob check needs the base model or a tinker:// path; skipping", flush=True)
                return None
            return await sc.create_sampling_client(base_model=BASE_MODEL)

        check_client = asyncio.run(mk())

    files = sorted(run_dir.rglob("*.eval"))
    files = [f for f in files if "/acts/" not in str(f)]
    stats = {"rollouts": 0, "skipped_done": 0, "skipped_parity": [], "passages": 0, "tokens": 0, "forward_s": 0.0}
    checks: list[dict] = []
    n_seen = n_checked = 0
    for f in files:
        log = read_eval_log(str(f), resolve_attachments=True)
        for s in log.samples or []:
            if shard and int(hashlib.sha1(s.uuid.encode()).hexdigest(), 16) % shard[1] != shard[0]:
                continue
            if a.limit is not None and n_seen >= a.limit:
                break
            n_seen += 1
            do_check = check_client is not None and n_checked < a.logprob_check
            done = rollout_done(out, s.uuid) and not a.overwrite
            if done:
                stats["skipped_done"] += 1
                if not do_check:
                    continue
            rs = render_sample(s, tok, check_hf_template=False)
            row = rollout_row(log, f, s)
            if not rs.ok:
                stats["skipped_parity"].append(s.uuid)
                print(f"[extract] skip {s.id} ep{s.epoch}: render parity failed", flush=True)
                continue
            ps = passage_rows(rs, s, log.eval.task, row["split"])
            for p in ps:  # the run's passages.jsonl, if any, must describe exactly these tokens
                e = expected.get(p["passage_id"])
                if expected and (e is None or (e["block_sha1"], e["tok_start"], e["tok_end"]) !=
                                 (p["block_sha1"], p["tok_start"], p["tok_end"])):
                    raise SystemExit(f"{p['passage_id']}: differs from passages.jsonl; rerun acts/passages.py")
            if not ps:
                continue
            P = len(ps)
            acts = torch.empty(P, len(layers), len(POOLINGS), lm.model.config.hidden_size, dtype=torch.float16)
            if do_check:
                n_checked += 1
            for b in rs.blocks:
                # an already-extracted rollout is only re-run for the check: no pooling, nothing written
                idx = [] if done else [i for i, p in enumerate(ps) if p["block"] == b.index]
                if not idx and not do_check:
                    continue
                spans = [(ps[i]["tok_start"], ps[i]["tok_end"]) for i in idx]
                want_lp = do_check and len(b.token_ids) <= a.max_check_tokens
                t1 = time.time()
                pooled, lps = forward_block(lm, b.token_ids, spans, layers, want_lp)
                stats["forward_s"] += time.time() - t1
                stats["tokens"] += len(b.token_ids)
                if not torch.isfinite(pooled).all():
                    raise SystemExit(f"{s.uuid} block {b.index}: non-finite activations")
                for r, i in enumerate(idx):
                    acts[i] = pooled[r].to(torch.float16)
                if want_lp:
                    theirs = asyncio.run(tinker_logprobs(check_client, b.token_ids))
                    c = compare_logprobs(lps, theirs, [b.turn_regions[t] for t in b.turns if t in b.turn_regions])
                    c.update(sample_uuid=s.uuid, block=b.index, block_len=len(b.token_ids))
                    checks.append(c)
                    print(f"[extract] logprob check {s.id} block {b.index} ({len(b.token_ids)} tok): sampled "
                          f"tokens mean |diff| {c['sampled_mean_abs_diff']:.4f}, mean diff "
                          f"{c['sampled_mean_signed_diff']:+.4f} ({c['sampled_tokens']} tok); all tokens mean "
                          f"|diff| {c['mean_abs_diff']:.4f}", flush=True)
            if done:
                continue
            index_rows = [{k: p.get(k) for k in INDEX_FIELDS} for p in ps]
            write_rollout(out, s.uuid, acts, index_rows)
            stats["rollouts"] += 1
            stats["passages"] += P
            print(f"[extract] {s.id} ep{s.epoch} ({row['split']}): {P} passages, {len(rs.blocks)} blocks, "
                  f"{sum(len(b.token_ids) for b in rs.blocks)} tokens", flush=True)

    rows = build_index(out)
    prev = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    meta = {
        "model": lm.info,
        "tokenizer": BASE_MODEL,
        "layers": layers,
        "poolings": list(POOLINGS),
        "hidden": lm.model.config.hidden_size,
        "dtype": "float16",
        "hook": "decoder layer output (residual stream after the block)",
        "n_rollouts": len({r["sample_uuid"] for r in rows}),
        "n_passages": len(rows),
        "this_job": {**stats, "shard": a.shard, "tokens_per_s": stats["tokens"] / stats["forward_s"] if stats["forward_s"] else None,
                     "wall_s": time.time() - t0},
        # a resumed job with nothing left to check keeps the earlier job's check
        "logprob_check": {"verdict": logprob_verdict(checks), "blocks": checks} if checks
        else prev.get("logprob_check"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if rows:  # sanity reference: RMS norm of mean-pooled activations at the first, middle and last stored layer
        from acts.store import load_activations

        meta["norm_mean_pooled"] = {
            li: float(math.sqrt((load_activations(out, li, "mean")[0] ** 2).sum(1).mean()))
            for li in (layers[0], layers[len(layers) // 2], layers[-1])
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        print(f"[extract] norm of mean-pooled activations by layer: "
              f"{ {k: float(f'{v:.3g}') for k, v in meta['norm_mean_pooled'].items()} }")
    v = meta["logprob_check"]["verdict"] if meta.get("logprob_check") else None
    print(f"\n[extract] done: {stats['rollouts']} rollouts written ({stats['skipped_done']} already done, "
          f"{len(stats['skipped_parity'])} skipped for parity), {stats['passages']} passages, "
          f"{stats['tokens']} tokens in {stats['forward_s']:.1f}s forward; index has {len(rows)} passages")
    if v:
        print(f"[extract] logprob check vs Tinker: {'PASS' if v['ok'] else 'FAIL'} "
              f"(sampled tokens: mean |diff| {v['sampled_mean_abs_diff']:.4f}, mean diff "
              f"{v['sampled_mean_signed_diff']:+.4f}, {v['sampled_tokens']} tokens; {v['criterion']})")
    return 0 if (v is None or v["ok"]) else 1


if __name__ == "__main__":
    if main():
        sys.exit(1)
