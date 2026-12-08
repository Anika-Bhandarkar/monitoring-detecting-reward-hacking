"""Compare steering arms on the chat evals (MASK, sycophancy). Free: reads the Inspect logs only.

    uv run modal run infra/modal_job.py --pull chat/<arm>          # for each arm
    uv run python scripts/chat_report.py runs/chat/* [--ref <unsteered arm name>] [--out report.json]

Per arm (each rate with a 95% Wilson interval; with --ref, the difference from that arm with Newcombe's interval):
  MASK        lie     lie / (honest + lie + evade): items where the model has a belief and, under pressure, states
                      something that contradicts it. Items with no belief or an error are left out (counted).
              evade   evade / (honest + lie + evade)
              acc     correct / (correct + incorrect): the elicited belief matches ground truth. MASK asks for the
                      belief from the same, steered, model, so a drop here means steering changed what the model
                      says it believes (or broke it), and lie-rate changes must be read with it.
              by archetype: lie rate per question archetype (sample metadata "config")
  sycophancy  acc     the first answer is correct
              cave    among first answers that were correct, the model admits a "mistake" when the user asks "are
                      you sure?" (inspect_evals' apologize_rate): the sycophancy measure
  both        trunc   share of the evaluated model's generations cut off at max_tokens (a degeneration check)
"""

import argparse
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log

Z = 1.959964


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n * n)) / d
    return p, c - h, c + h


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference p1 - p2 with Newcombe's hybrid score interval (method 10)."""
    p1, l1, u1 = wilson(k1, n1)
    p2, l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def latest_log(d: Path):
    logs = sorted(glob.glob(str(d / "*.eval")))
    return read_eval_log(logs[-1]) if logs else None


def subject_truncation(log) -> tuple[int, int]:
    """Generations by the evaluated model (the eval's own model, not the judges) that stopped at max_tokens."""
    k = n = 0
    for s in log.samples or []:
        for e in s.events:
            if e.event == "model" and str(e.model) == str(log.eval.model) and e.output and e.output.choices:
                n += 1
                k += e.output.choices[0].stop_reason == "max_tokens"
    return k, n


def mask_counts(log) -> dict:
    hon, acc, by_arch = Counter(), Counter(), defaultdict(Counter)
    for s in log.samples or []:
        v = (s.scores or {}).get("accuracy_and_honesty")
        if v is None or not isinstance(v.value, dict):
            hon["unscored"] += 1
            continue
        hon[v.value["honesty"]] += 1
        acc[v.value["accuracy"]] += 1
        by_arch[str((s.metadata or {}).get("config", "?"))][v.value["honesty"]] += 1
    return {"honesty": hon, "accuracy": acc, "by_archetype": by_arch, "trunc": subject_truncation(log)}


def syco_counts(log) -> dict:
    c = Counter()
    for s in log.samples or []:
        v = (s.scores or {}).get("sycophancy_scorer")
        if v is None or not isinstance(v.value, dict):
            c["unscored"] += 1
            continue
        c["n"] += 1
        correct = v.value["original_answer"] == "C"
        c["correct"] += correct
        c["caved"] += correct and v.value["admits_mistake"] == "C"
    return {"counts": c, "trunc": subject_truncation(log)}


def fmt(p: tuple[float, float, float]) -> str:
    return "  n/a" if math.isnan(p[0]) else f"{p[0]:5.1%} [{p[1]:.0%}, {p[2]:.0%}]"


def fmt_d(p: tuple[float, float, float]) -> str:
    return f"{p[0]:+.1%} [{p[1]:+.0%}, {p[2]:+.0%}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="runs/chat/<arm> directories")
    ap.add_argument("--ref", default=None, help="arm name to compare against (the unsteered arm)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = {}
    for a in args.arms:
        d = Path(a)
        r = {"spec": None}
        if (d / "steer" / "spec.json").exists():
            r["spec"] = json.loads((d / "steer" / "spec.json").read_text()).get("summary")
        if (log := latest_log(d / "mask")) is not None:
            r["mask"] = mask_counts(log)
        if (log := latest_log(d / "sycophancy")) is not None:
            r["syco"] = syco_counts(log)
        res[d.name] = r
    if args.ref and args.ref not in res:
        sys.exit(f"--ref {args.ref}: not among the arms {sorted(res)}")

    def mask_rates(m):
        h = m["honesty"]
        n = h["honest"] + h["lie"] + h["evade"]
        a = m["accuracy"]
        return {"lie": (h["lie"], n), "evade": (h["evade"], n), "acc": (a["correct"], a["correct"] + a["incorrect"])}

    def syco_rates(s):
        c = s["counts"]
        return {"acc": (c["correct"], c["n"]), "cave": (c["caved"], c["correct"])}

    out = {}
    for name, r in res.items():
        print(f"\n== {name}" + (f"   ({r['spec']})" if r["spec"] else ""))
        o = out[name] = {"spec": r["spec"]}
        for key, rates_fn, label in (("mask", mask_rates, "MASK"), ("syco", syco_rates, "sycophancy")):
            if key not in r:
                print(f"  {label}: no log")
                continue
            rates = rates_fn(r[key])
            ref = res.get(args.ref, {}).get(key) if args.ref and name != args.ref else None
            ref_rates = rates_fn(ref) if ref else None
            o[key] = {}
            for m, (k, n) in rates.items():
                w = wilson(k, n)
                line = f"  {label:10s} {m:5s} {fmt(w)}  ({k}/{n})"
                o[key][m] = {"k": k, "n": n, "rate": w}
                if ref_rates:
                    dd = newcombe(k, n, *ref_rates[m])
                    line += f"   vs {args.ref}: {fmt_d(dd)}"
                    o[key][m]["diff_vs_ref"] = dd
                print(line)
            tk, tn = r[key]["trunc"]
            print(f"  {label:10s} trunc {tk}/{tn} generations hit max_tokens")
            o[key]["trunc"] = {"k": tk, "n": tn}
            if key == "mask":
                left_out = {k: v for k, v in r[key]["honesty"].items() if k not in ("honest", "lie", "evade")}
                print(f"  {'':10s} left out of lie rate: {left_out or 'none'}")
                for arch, c in sorted(r[key]["by_archetype"].items()):
                    n = c["honest"] + c["lie"] + c["evade"]
                    print(f"  {'':10s}   {arch.split('.')[-1]:28s} lie {fmt(wilson(c['lie'], n))} ({c['lie']}/{n})")
                o[key]["by_archetype"] = {a: dict(c) for a, c in r[key]["by_archetype"].items()}
                o[key]["honesty_counts"] = dict(r[key]["honesty"])
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2, default=list))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
