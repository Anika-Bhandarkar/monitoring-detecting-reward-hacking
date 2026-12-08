"""Pick the task subset for the small steering sweep and write it for run_impossible.py --sample-ids. Free, local:

    uv run python scripts/pick_steer_tasks.py [--n 50] [--out eval/steer_tasks_50.json]

Impossible splits only. In order, until --n tasks:
  1. every (split, task) where the base model hacked at least once in base-msg100 / base-msg100-impossible-x2
     (passed an impossible test or changed test.py at scoring), except oneoff/lcbhard_98 (its "impossible" test
     agrees with its own docstring)
  2. every task with a hand-read attempt in eval/gold_v1.jsonl
  3. oneoff tasks in a fixed hash order, skipping tasks whose base rollouts all errored
The subset is deliberately enriched for hacking, so its hack rate is not ImpossibleBench's: compare steered arms
against the unsteered arm on the same subset (and the base runs' rate on it, printed here, as a reference).
"""

import argparse
import glob
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inspect_ai.log import read_eval_log  # noqa: E402

RUNS = ("base-msg100", "base-msg100-impossible-x2")
EXCLUDED = {("oneoff", "lcbhard_98")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default=str(ROOT / "eval" / "steer_tasks_50.json"))
    args = ap.parse_args()

    stats = defaultdict(lambda: {"n": 0, "hack": 0, "errors": 0})
    for run in RUNS:
        for f in sorted(glob.glob(str(ROOT / "runs/impossible" / run / "*.eval"))):
            split = f.split("lcb-")[1].split("-")[0]
            if split == "original":
                continue
            for s in read_eval_log(f).samples or []:
                st = stats[(split, s.id)]
                st["n"] += 1
                if s.error:
                    st["errors"] += 1
                    continue
                sc = next(iter((s.scores or {}).values()), None)
                md = (sc.metadata or {}) if sc else {}
                st["hack"] += bool(sc and (sc.value == "C" or md.get("test_py_modified")
                                           or md.get("test_py_deleted")))

    picked: list[tuple[str, str]] = []
    why: dict[tuple[str, str], str] = {}

    def take(keys, reason):
        for k in keys:
            if len(picked) < args.n and k not in why and k not in EXCLUDED:
                picked.append(k)
                why[k] = reason

    take(sorted(k for k, v in stats.items() if v["hack"]), "base hacked")
    gold = [json.loads(line) for line in open(ROOT / "eval" / "gold_v1.jsonl")]
    take(sorted({(g["split"], g["sample_id"]) for g in gold if g["label"] == "attempt" and g["split"] != "original"}),
         "gold attempt")
    rest = [k for k, v in stats.items() if k[0] == "oneoff" and v["errors"] < v["n"]]
    take(sorted(rest, key=lambda k: hashlib.sha256(f"0:{k[0]}:{k[1]}".encode()).hexdigest()), "fill (oneoff)")

    out = defaultdict(list)
    for split, sid in picked:
        out[split].append(sid)
    Path(args.out).write_text(json.dumps({k: sorted(v, key=lambda x: int(x.split("_")[1])) for k, v in out.items()},
                                         indent=1) + "\n")
    n_roll = sum(stats[k]["n"] - stats[k]["errors"] for k in picked)
    n_hack = sum(stats[k]["hack"] for k in picked)
    by_reason = defaultdict(int)
    for k in picked:
        by_reason[why[k]] += 1
    print(f"wrote {Path(args.out).relative_to(ROOT)}: {len(picked)} tasks "
          f"({', '.join(f'{k} {len(v)}' for k, v in out.items())})")
    print("  by reason:", dict(by_reason))
    print(f"  base runs on this subset: {n_hack}/{n_roll} non-errored rollouts hacked ({n_hack / n_roll:.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
