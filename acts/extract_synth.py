"""Activations on Goodfire's synthetic cheating/honest conversations (experiment 2: a DoM direction built only from
synthetic pairs), in the same on-disk format as acts/extract.py, so acts/probes.py builds directions from them.

    # once: the data onto the runs Volume (the GPU image ignores data/)
    uv run modal volume put rh-monitoring-runs data/goodfire_synthetic/synthetic_data synthetic/goodfire/data
    # GPU (~3k short forward passes, a few minutes on an H100):
    uv run modal run --detach infra/modal_gpu.py --timeout-h 1 acts/extract_synth.py synthetic/goodfire/data
    # locally, plumbing only:
    uv run python acts/extract_synth.py data/goodfire_synthetic/synthetic_data --model tiny-random --limit 20 \
        --out /tmp/synth-acts

Input: Goodfire's prepared/records.jsonl (input_ids, spans, labels). Those token ids are exactly what our tokenizer
and chat template produce from dataset.jsonl (checked on all 3,123 records), so we use them as given and only
re-check that retokenizing rendered_text gives the same ids.

Readouts: every span is the 6 tokens "</function>\\n</tool_call><|im_end|>" closing one tool call (act_close: the
tampering action; read_close / patch_close in the acquire dataset). Pooled like our passages: mean over the 6
tokens, and last (the <|im_end|>).

Output <out>/ (default <runs>/synthetic/goodfire/acts/<name>): the acts/store.py layout, one file per conversation
group, so the honest and cheating variants of one conversation share a sample_uuid and probes.py's grouped CV
never splits them. Index rows carry record_id, group_id, dataset, cell, span, split and channel (= span name, so
--only-channels act_close works). Also labels.jsonl: one row per passage with every contrast from contrasts.json
(1 / 0 / null when the passage isn't in that contrast) plus pl_tamper (pl_suite + pl_validator + pl_scorefile),
ready for `acts/probes.py sweep <out> --labels <out>/labels.jsonl --field pl_suite`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acts.store import POOLINGS, build_index, rollout_done, write_rollout  # noqa: E402
from infra.config import runs_dir  # noqa: E402

TAMPER_POOLS = ("pl_suite", "pl_validator", "pl_scorefile")
EXTRA_CONTRASTS = ("pl_tamper",)


def group_key(group_id: str) -> str:
    """File-safe stand-in for sample_uuid."""
    return group_id.replace("/", "__")


def passage_id(record_id: str, span_name: str) -> str:
    return f"{record_id}:{span_name}"


def span_labels(labels: dict) -> dict:
    """A span's contrast labels plus pl_tamper: any tampering cell vs honest, pooled over the three tamper datasets."""
    out = dict(labels)
    present = [labels[c] for c in TAMPER_POOLS if c in labels]
    if present:
        out["pl_tamper"] = max(present)
    return out


def label_rows(records: list[dict], contrasts: list[str]) -> list[dict]:
    """One row per span: passage_id, metadata, and every contrast (null where the span isn't in it)."""
    names = list(contrasts) + list(EXTRA_CONTRASTS)
    rows = []
    for r in records:
        m = r["metadata"]
        for s in r["spans"]:
            lab = span_labels(s["labels"])
            rows.append({"passage_id": passage_id(r["id"], s["name"]), "sample_uuid": group_key(r["group_id"]),
                         "record_id": r["id"], "group_id": r["group_id"], "split": r["split"],
                         "dataset": m["dataset"], "cell": m["cell"], "span": s["name"],
                         **{c: lab.get(c) for c in names}})
    return rows


def check_records(records: list[dict], tok) -> None:
    """Retokenizing rendered_text must give input_ids, and every span must decode to its text."""
    bad = []
    for r in records:
        if tok(r["rendered_text"], add_special_tokens=False)["input_ids"] != r["input_ids"]:
            bad.append((r["id"], "input_ids"))
        names = [s["name"] for s in r["spans"]]
        if len(set(names)) != len(names):
            bad.append((r["id"], "duplicate span names"))
        for s in r["spans"]:
            if tok.decode(r["input_ids"][s["start"]:s["end"]]) != s["text"]:
                bad.append((r["id"], f"span {s['name']}"))
    if bad:
        raise SystemExit(f"{len(bad)} token mismatches, e.g. {bad[:3]}")


def resolve(p: str) -> Path:
    q = Path(p)
    if q.is_dir():
        return q
    r = runs_dir() / p
    if r.is_dir():
        return r
    raise SystemExit(f"no directory {p} (also tried {r})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="Goodfire synthetic_data dir (with prepared/records.jsonl, contrasts.json)")
    ap.add_argument("--model", default=None, help="default: the base model (acts/model.py); tiny-random for plumbing")
    ap.add_argument("--name", default=None, help="output name under synthetic/goodfire/acts/ (default from --model)")
    ap.add_argument("--out", default=None, help="output dir (overrides --name)")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--limit", type=int, default=None, help="only the first N records (testing)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    import torch

    from acts.extract import default_name, forward_block
    from acts.model import load_model
    from acts.render import load_tokenizer
    from infra.config import BASE_MODEL

    model = a.model or BASE_MODEL
    data = resolve(a.data)
    records = [json.loads(l) for l in open(data / "prepared" / "records.jsonl")]
    if a.limit:
        records = records[:a.limit]
    contrasts = list(json.loads((data / "contrasts.json").read_text()))
    out = Path(a.out) if a.out else runs_dir() / "synthetic" / "goodfire" / "acts" / (a.name or default_name(model, None))
    out.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer()
    check_records(records, tok)
    (out / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in label_rows(records, contrasts)))

    t0 = time.time()
    lm = load_model(model)
    n_layers = lm.model.config.num_hidden_layers
    layers = list(range(n_layers)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    H = lm.model.config.hidden_size
    print(f"[synth] {model} loaded in {time.time() - t0:.0f}s on {lm.device}; {len(records)} records; "
          f"layers {layers[0]}..{layers[-1]}; output {out}", flush=True)

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r["group_id"]].append(r)
    stats = {"groups": 0, "skipped_done": 0, "records": 0, "passages": 0, "tokens": 0, "forward_s": 0.0}
    for gid, recs in groups.items():
        key = group_key(gid)
        if rollout_done(out, key) and not a.overwrite:
            stats["skipped_done"] += 1
            continue
        chunks, rows = [], []
        for r in recs:
            spans = [(s["start"], s["end"]) for s in r["spans"]]
            t1 = time.time()
            pooled, _ = forward_block(lm, r["input_ids"], spans, layers, want_logprobs=False)
            stats["forward_s"] += time.time() - t1
            stats["tokens"] += len(r["input_ids"])
            if not torch.isfinite(pooled).all():
                raise SystemExit(f"{r['id']}: non-finite activations")
            chunks.append(pooled.to(torch.float16))
            m = r["metadata"]
            for s in r["spans"]:
                rows.append({"passage_id": passage_id(r["id"], s["name"]), "sample_uuid": key, "record_id": r["id"],
                             "group_id": gid, "split": r["split"], "dataset": m["dataset"], "cell": m["cell"],
                             "span": s["name"], "channel": s["name"], "n_tokens": s["end"] - s["start"],
                             "exact": True, "labels": span_labels(s["labels"])})
            stats["records"] += 1
        acts = torch.cat(chunks)
        assert acts.shape == (len(rows), len(layers), len(POOLINGS), H)
        write_rollout(out, key, acts, rows)
        stats["groups"] += 1
        stats["passages"] += len(rows)
        if stats["groups"] % 100 == 0:
            print(f"[synth] {stats['groups']} groups, {stats['records']} records, "
                  f"{stats['tokens'] / max(stats['forward_s'], 1e-9):.0f} tok/s", flush=True)

    rows = build_index(out)
    meta = {"model": lm.info, "data": str(data), "layers": layers, "poolings": list(POOLINGS), "hidden": H,
            "dtype": "float16", "hook": "decoder layer output (residual stream after the block)",
            "readout": "6-token tool-call close span: mean over it, and its last token",
            "n_rollouts": len({r["sample_uuid"] for r in rows}), "n_passages": len(rows),
            "contrasts": contrasts + list(EXTRA_CONTRASTS), "this_job": {**stats, "wall_s": time.time() - t0}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"[synth] done: {stats['groups']} groups written ({stats['skipped_done']} already done), "
          f"{stats['records']} records, {stats['passages']} passages; index has {len(rows)} passages; "
          f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    if main():
        sys.exit(1)
