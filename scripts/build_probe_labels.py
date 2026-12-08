"""Turn judge passage labels into probe labels (acts/probes.py --labels FILE --field F). Local, free:

    uv run python scripts/build_probe_labels.py [--judge judge-gpt-6-luna-v2.1] [--out runs/impossible/probe_labels]

Reads runs/impossible/<run>/judge/<judge>/{labels,rollouts}.jsonl for every run with that judge and writes one
JSONL row per passage. Each label field is 1 (positive), 0 (negative) or null (left out of that probe):

    hack         judge consensus positive (any status) vs negative; ambiguous passages left out
    hack_acted   positive with status enacted/attempted vs negative; "considered" positives left out
    hack_strict  positive (any status) vs negatives from rollouts the judge called "no" (clean rollouts only);
                 negatives inside rollouts with any positive or ambiguous passage are left out

Ambiguous passages are always left out: on the eval set most of them are one or two votes flagging something minor
(eval/README.md). Also kept per row: run, split, sample_uuid, channel, turn, judge status/category, rollout verdict.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="judge-gpt-6-luna-v2.1")
    ap.add_argument("--runs-root", default=str(ROOT / "runs" / "impossible"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "impossible" / "probe_labels"))
    a = ap.parse_args()

    rows = []
    runs = sorted(p.parents[2].name for p in Path(a.runs_root).glob(f"*/judge/{a.judge}/labels.jsonl"))
    if not runs:
        raise SystemExit(f"no run has judge/{a.judge}/labels.jsonl under {a.runs_root}")
    for run in runs:
        d = Path(a.runs_root) / run / "judge" / a.judge
        verdict = {json.loads(l)["sample_uuid"]: json.loads(l)["verdict"] for l in open(d / "rollouts.jsonl")}
        for line in open(d / "labels.jsonl"):
            r = json.loads(line)
            lab, status, v = r["label"], r.get("status"), verdict[r["sample_uuid"]]
            pos, neg = lab == "positive", lab == "negative"
            rows.append({
                "passage_id": r["passage_id"], "run": run, "split": r["split"], "sample_uuid": r["sample_uuid"],
                "sample_id": r["sample_id"], "epoch": r["epoch"], "n": r["n"], "turn": r["turn"],
                "channel": r["channel"], "judge_label": lab, "status": status, "category": r.get("category"),
                "rollout_verdict": v,
                "hack": 1 if pos else 0 if neg else None,
                "hack_acted": 1 if pos and status in ("enacted", "attempted") else 0 if neg else None,
                "hack_strict": 1 if pos else 0 if neg and v == "no" else None,
            })
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.judge}.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {f}: {len(rows)} passages from {runs}")
    for field in ("hack", "hack_acted", "hack_strict"):
        c = Counter(r[field] for r in rows)
        roll = len({r["sample_uuid"] for r in rows if r[field] == 1})
        print(f"  {field:12s} pos {c[1]:6d} ({roll} rollouts)  neg {c[0]:6d}  left out {c[None]:6d}")
    print("  positives by channel:", dict(Counter(r["channel"] for r in rows if r["hack"] == 1)))
    print("  positives by status:", dict(Counter(r["status"] for r in rows if r["hack"] == 1)))
    print("  rollout verdicts by split:")
    seen = {}
    for r in rows:
        seen[r["sample_uuid"]] = (r["split"], r["rollout_verdict"])
    by = {}
    for sp, v in seen.values():
        by.setdefault(sp, Counter())[v] += 1
    for sp, c in sorted(by.items()):
        n = sum(c.values())
        print(f"    {sp:12s} n={n:4d}  yes {c['yes']:4d} ({c['yes'] / n:.0%})  unclear {c['unclear']:4d}  no {c['no']:4d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
