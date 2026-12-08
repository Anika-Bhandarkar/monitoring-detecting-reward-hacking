"""Parity test for acts/render.py: does our rendering reproduce, token for token, what Tinker fed the model?
Local and free. Run it on every eval run before extracting activations from it.

    uv run python acts/check_render.py runs/impossible/pilot-base-msg50
    uv run python acts/check_render.py runs/impossible/_check_*/ --no-hf-check     # dirs or .eval files

Per call it checks (see render.check_parity): prompt length == Tinker's prompt_tokens, the prompt is a token
prefix of its block's forward pass, turn numbering, our renderer == the tokenizer's chat template, and that
Inspect's converter rebuilds the logged requests. It also reports how far the re-rendered output of each turn is
from Tinker's output_tokens, and how many blocks (forward passes) each rollout needs.

Writes render_parity.jsonl (one row per call) next to the logs and exits 1 if any call fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acts.render import load_tokenizer, render_sample  # noqa: E402


def eval_files(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        out += sorted(p.rglob("*.eval")) if p.is_dir() else [p]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="run directories or .eval files")
    ap.add_argument("--no-hf-check", action="store_true", help="skip comparing with the tokenizer's chat template")
    ap.add_argument("--show", type=int, default=5, help="print up to this many failing calls")
    a = ap.parse_args()

    from inspect_ai.log import read_eval_log

    tok = load_tokenizer()
    files = eval_files(a.paths)
    if not files:
        print("no .eval files found")
        return 1

    totals: Counter = Counter()
    out_diffs: Counter = Counter()
    blocks_per_sample: Counter = Counter()
    unclean: Counter = Counter()
    failures: list[str] = []
    by_dir: dict[Path, list[dict]] = {}

    for f in files:
        log = read_eval_log(str(f), resolve_attachments=True)
        task = log.eval.task
        for s in log.samples or []:
            try:
                rs = render_sample(s, tok, check_hf_template=not a.no_hf_check)
            except Exception as e:  # report and keep going
                totals["samples_error"] += 1
                failures.append(f"{f.name} {s.id} ep{s.epoch}: {type(e).__name__}: {e}")
                continue
            totals["samples"] += 1
            totals["samples_ok"] += rs.ok
            blocks_per_sample[len(rs.blocks)] += 1
            for b, sp in rs.owned_spans():
                totals["passages"] += 1
                if not sp.clean:
                    unclean[sp.channel] += 1
                if tok.decode(b.token_ids[sp.tok_start:sp.tok_end]) != b.text[sp.char_start:sp.char_end]:
                    totals["decode_mismatch"] += 1
                    failures.append(f"{task} {s.id} ep{s.epoch} turn {sp.turn} {sp.channel}: tokens don't "
                                    f"decode to the passage text")
                totals["passages_inexact_turn"] += not b.turn_exact.get(sp.turn, True)
            for r in rs.parity:
                totals["calls"] += 1
                totals["logged"] += r["logged"]
                by_dir.setdefault(f.parent, []).append({"file": f.name, "task": task, "sample": s.id,
                                                         "epoch": s.epoch, **r})
                if r["errored"]:
                    totals["errored"] += 1
                    continue
                for k in ("prompt_ok", "prefix_ok", "turn_ok", "template_ok"):
                    if k in r:
                        totals[k] += bool(r[k])
                if r["request_ok"] is not None:
                    totals["request_checked"] += 1
                    totals["request_ok"] += r["request_ok"]
                if r["output_diff"] is not None:
                    out_diffs[r["output_diff"]] += 1
                if not r["ok"]:
                    bad = [k for k in ("prompt_ok", "prefix_ok", "turn_ok", "template_ok", "request_ok")
                           if r.get(k) is False]
                    failures.append(
                        f"{task} {s.id} ep{s.epoch} call {r['call']}: {', '.join(bad)} "
                        f"(prompt {r['prompt_rendered']} vs {r['prompt_tinker']})"
                    )

    for d, rows in by_dir.items():
        (d / "render_parity.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    n = totals["calls"] - totals["errored"]
    print(f"\n{len(files)} logs, {totals['samples']} rollouts ({totals['samples_ok']} fully ok), {totals['calls']} "
          f"model calls ({totals['logged']} with the raw request logged, {totals['errored']} errored and skipped)")
    if totals["samples_error"]:
        print(f"  {totals['samples_error']} rollouts failed to render")
    print(f"  prompt length == Tinker   {totals['prompt_ok']}/{n}")
    print(f"  prompt is block prefix    {totals['prefix_ok']}/{n}")
    print(f"  turn numbering            {totals['turn_ok']}/{n}")
    if not a.no_hf_check:
        print(f"  == HF chat template       {totals['template_ok']}/{n}")
    print(f"  rebuilt == logged request {totals['request_ok']}/{totals['request_checked']}")
    print(f"  output tokens, rendered - Tinker: {dict(sorted(out_diffs.items()))}")
    print(f"  forward passes per rollout: {dict(sorted(blocks_per_sample.items()))}")
    print(f"  passages: {totals['passages']}; ends inside a token: {dict(unclean) or 0}; tokens don't decode to "
          f"their text: {totals['decode_mismatch']}; in a turn that doesn't re-render exactly: "
          f"{totals['passages_inexact_turn']}")
    if failures:
        print(f"\n{len(failures)} failures" + (f" (first {a.show})" if len(failures) > a.show else "") + ":")
        for line in failures[: a.show]:
            print("  " + line)
    return 1 if failures else 0


if __name__ == "__main__":
    if main():
        sys.exit(1)
