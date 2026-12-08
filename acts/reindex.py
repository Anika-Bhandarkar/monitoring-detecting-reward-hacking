"""Rebuild index.jsonl and the counts in meta.json of an activations dir from its per-rollout files.

Needed after `acts/extract.py --shard`: each Modal container sees only its own writes until it reloads the Volume,
so every shard rebuilds the index from what it can see and the last one to finish overwrites meta.json.

    uv run modal run infra/modal_job.py --wait acts/reindex.py impossible/<run>/acts/base \
        [--logprob-check '{"ok": true, ...}'] [--shards '[{...}, ...]']

--logprob-check: the verdict printed by shard 0, if a later shard's meta.json dropped it.
--shards: per-shard stats to record under meta["shards"].
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acts.store import build_index  # noqa: E402
from infra.config import runs_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("acts_dir")
    ap.add_argument("--logprob-check", default=None)
    ap.add_argument("--shards", default=None)
    a = ap.parse_args()
    d = Path(a.acts_dir)
    if not d.is_dir():
        d = runs_dir() / a.acts_dir
    rows = build_index(d)
    meta = json.loads((d / "meta.json").read_text())
    n_files = len(list(d.glob("*.safetensors")))
    meta["n_rollouts"] = len({r["sample_uuid"] for r in rows})
    meta["n_passages"] = len(rows)
    if a.logprob_check and not meta.get("logprob_check"):
        meta["logprob_check"] = {"verdict": json.loads(a.logprob_check), "blocks": None,
                                 "note": "verdict copied from shard 0's log by acts/reindex.py"}
    if a.shards:
        meta["shards"] = json.loads(a.shards)
    meta.pop("this_job", None) if a.shards else None
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"[reindex] {d}: {meta['n_rollouts']} rollouts ({n_files} activation files), {meta['n_passages']} passages")
    return 0 if meta["n_rollouts"] == n_files else 1


if __name__ == "__main__":
    sys.exit(main())
