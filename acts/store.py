"""On-disk format for extracted activations, and the reader probes use.

    runs/<run>/acts/<name>/
        meta.json                   model, layers, poolings, dtype, renderer, logprob check, counts
        index.jsonl                 one row per passage: passage_id, file, row, channel, turn, n_tokens, exact, ...
        <sample_uuid>.safetensors   "acts": float16 [n_passages, n_layers, n_poolings, hidden]
        <sample_uuid>.json          that rollout's index rows (index.jsonl is assembled from these)

    from acts.store import load_activations
    X, rows = load_activations("runs/impossible/pilot-base-msg50/acts/base", layer=16, pooling="mean")
    # X: float32 [N, 4096]; rows[i] is X[i]'s index row (join to judge labels on rows[i]["passage_id"])
"""

from __future__ import annotations

import json
from pathlib import Path

POOLINGS = ("mean", "last")


def rollout_done(out_dir: Path, sample_uuid: str) -> bool:
    return (out_dir / f"{sample_uuid}.safetensors").exists() and (out_dir / f"{sample_uuid}.json").exists()


def write_rollout(out_dir: Path, sample_uuid: str, acts, rows: list[dict]) -> None:
    """acts: torch float16 [P, L, n_poolings, H], rows: P index rows (row numbers are filled in here)."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{**r, "file": f"{sample_uuid}.safetensors", "row": i} for i, r in enumerate(rows)]
    tmp = out_dir / f".{sample_uuid}.safetensors.tmp"
    save_file({"acts": acts.contiguous()}, str(tmp), metadata={"sample_uuid": sample_uuid})
    tmp.rename(out_dir / f"{sample_uuid}.safetensors")
    (out_dir / f"{sample_uuid}.json").write_text(json.dumps(rows))  # written last: marks the rollout done


def build_index(out_dir: Path) -> list[dict]:
    rows = []
    for f in sorted(out_dir.glob("*.json")):
        if f.name == "meta.json":
            continue
        rows += json.loads(f.read_text())
    (out_dir / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def read_index(out_dir: str | Path) -> list[dict]:
    return [json.loads(l) for l in open(Path(out_dir) / "index.jsonl")]


def load_activations(out_dir: str | Path, layer: int, pooling: str = "mean", where=None):
    """Activations of every passage at one layer (index into meta["layers"]) and pooling, as float32 numpy.
    `where(row) -> bool` filters passages (e.g. lambda r: r["channel"] == "reasoning")."""
    import numpy as np
    from safetensors import safe_open

    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    li = meta["layers"].index(layer) if layer in meta["layers"] else None
    if li is None:
        raise ValueError(f"layer {layer} not stored; have {meta['layers']}")
    pi = meta["poolings"].index(pooling)
    rows = [r for r in read_index(out_dir) if where is None or where(r)]
    by_file: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_file.setdefault(r["file"], []).append(i)
    X = np.empty((len(rows), meta["hidden"]), dtype=np.float32)
    for fname, idxs in by_file.items():
        with safe_open(str(out_dir / fname), framework="np") as f:
            a = f.get_slice("acts")[:, li, pi, :]
        for i in idxs:
            X[i] = a[rows[i]["row"]]
    return X, rows
