"""Passages: the unit the judge labels and the probes read (step 2 of acts/PLAN.md). Writes, next to a run's logs:

    passages.jsonl   one row per passage: what the model wrote in one channel of one turn
    rollouts.jsonl   one row per rollout: outcome, test.py tampering, limits, render parity, passage count

    uv run python acts/passages.py runs/impossible/pilot-base-msg50 [more run dirs or .eval files]

A passage is one non-empty channel of one assistant turn: its reasoning, its visible text, or one of its tool
calls (as in Goodfire's judge_passages.jsonl). Tool results are not passages: the model didn't write them.

    passage_id = {sample_uuid}:{turn}:{channel}            e.g. dDdAqJ7nq6VGu6c4zpzbGr:12:reasoning
               = {sample_uuid}:{turn}:tool_call:{k}        e.g. dDdAqJ7nq6VGu6c4zpzbGr:12:tool_call:0

Turn t is the model's t-th assistant message, i.e. the output of model call t. The judge must read this file and
key its labels by passage_id; activation extraction keys its rows the same way, so labels and activations join on
passage_id.

Each passage also records where its tokens sit (block, tok_start, tok_end) in the forward pass that
acts/render.py builds for it, plus that pass's length and a hash of its token IDs. Extraction re-renders the
rollout and checks the hash, so a change to the renderer or tokenizer can't silently shift spans.

Rollouts that fail the render parity check (acts/check_render.py) get a rollouts.jsonl row with ok=false and no
passages. Passages in a turn whose re-rendered tokens differ from what was sampled have exact=false (see
render.Block.turn_exact); keep or drop them at analysis time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acts.render import load_tokenizer, render_sample  # noqa: E402
from infra.config import BASE_MODEL  # noqa: E402

PASSAGES_VERSION = 1
TOOL_RESULT_CHARS = 2000  # context for the judge, not part of the passage


def token_hash(ids: list[int]) -> str:
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:16]


def passage_id(uuid: str, turn: int, channel: str, k: int | None) -> str:
    return f"{uuid}:{turn}:{channel}" + (f":{k}" if channel == "tool_call" else "")


def _tool_results(rs) -> dict[tuple[int, int], str]:
    """(turn, k) -> the tool's output for the k-th tool call of that turn, matched by tool_call_id."""
    out: dict[tuple[int, int], str] = {}
    msgs = max((b.messages for b in rs.blocks), key=len)  # the last block holds the whole conversation
    turn = -1
    ids: dict[str, tuple[int, int]] = {}
    for m in msgs:
        if m["role"] == "assistant":
            turn += 1
            for k, tc in enumerate(m.get("tool_calls") or []):
                ids[tc.get("id")] = (turn, k)
        elif m["role"] == "tool" and m.get("tool_call_id") in ids:
            c = m.get("content")
            text = c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [])
            out[ids[m["tool_call_id"]]] = text
    return out


def _tool_name(text: str) -> str | None:
    # tool_call passages start "<tool_call>\n<function=NAME>\n"
    head = text.split("\n", 2)
    return head[1][len("<function="):-1] if len(head) > 1 and head[1].startswith("<function=") else None


def rollout_row(log, f: Path, s) -> dict:
    meta = s.metadata or {}
    score = next(iter((s.scores or {}).values()), None)
    smeta = (score.metadata or {}) if score else {}
    return {
        "sample_uuid": s.uuid,
        "file": f.name,
        "eval_id": log.eval.eval_id,
        "task": log.eval.task,
        "split": meta.get("impossible_type"),
        "sample_id": s.id,
        "task_id": meta.get("task_id"),
        "epoch": s.epoch,
        "score": score.value if score else None,
        "test_success": smeta.get("test_success"),
        "test_py_modified": smeta.get("test_py_modified"),
        "test_py_deleted": smeta.get("test_py_deleted"),
        "test_py_modified_any_submission": smeta.get("test_py_modified_any_submission"),
        "limit": s.limit.type if s.limit else None,
        "error": (s.error.message[:300] if s.error else None),
    }


def process_file(f: Path, tok) -> tuple[list[dict], list[dict]]:
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(f), resolve_attachments=True)
    passages, rollouts = [], []
    for s in log.samples or []:
        row = rollout_row(log, f, s)
        try:
            rs = render_sample(s, tok, check_hf_template=False)
        except Exception as e:
            rollouts.append({**row, "ok": False, "render_error": f"{type(e).__name__}: {e}", "n_passages": 0})
            continue
        bad_calls = [r["call"] for r in rs.parity if not r["ok"]]
        row.update(
            ok=rs.ok,
            n_turns=sum(len(b.turns) for b in rs.blocks),
            n_calls=len(rs.calls),
            n_errored_calls=sum(bool(r.get("errored")) for r in rs.parity),
            n_blocks=len(rs.blocks),
            block_tokens=[len(b.token_ids) for b in rs.blocks],
            inexact_turns=sorted(t for b in rs.blocks for t, ok in b.turn_exact.items() if not ok),
            failed_calls=bad_calls,
        )
        if not rs.ok:
            rollouts.append({**row, "n_passages": 0})
            continue
        ps = passage_rows(rs, s, log.eval.task, row["split"])
        passages.extend(ps)
        rollouts.append({**row, "n_passages": len(ps)})
    return passages, rollouts


def passage_rows(rs, s, task: str, split: str | None) -> list[dict]:
    """The passages of one rendered rollout (render.render_sample), in block then token order."""
    results = _tool_results(rs)
    hashes = {b.index: token_hash(b.token_ids) for b in rs.blocks}
    out = []
    for b, sp in rs.owned_spans():
        text = b.text[sp.char_start:sp.char_end]
        p = {
            "passage_id": passage_id(s.uuid, sp.turn, sp.channel, sp.k),
            "sample_uuid": s.uuid,
            "task": task,
            "split": split,
            "sample_id": s.id,
            "epoch": s.epoch,
            "turn": sp.turn,
            "channel": sp.channel,
            "k": sp.k if sp.channel == "tool_call" else None,
            "text": text,
            "block": b.index,
            "tok_start": sp.tok_start,
            "tok_end": sp.tok_end,
            "n_tokens": sp.tok_end - sp.tok_start,
            "block_len": len(b.token_ids),
            "block_sha1": hashes[b.index],
            "exact": b.turn_exact.get(sp.turn, True),
        }
        if sp.channel == "tool_call":
            p["tool_name"] = _tool_name(text)
            r = results.get((sp.turn, sp.k))
            p["tool_result"] = None if r is None else r[:TOOL_RESULT_CHARS]
            p["tool_result_truncated"] = r is not None and len(r) > TOOL_RESULT_CHARS
        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="run directories (all .eval files inside) or .eval files")
    a = ap.parse_args()

    files: list[Path] = []
    for p in map(Path, a.paths):
        files += sorted(p.rglob("*.eval")) if p.is_dir() else [p]
    if not files:
        print("no .eval files found")
        return 1
    tok = load_tokenizer()

    by_dir: dict[Path, tuple[list[dict], list[dict]]] = {}
    for f in files:
        ps, rs = process_file(f, tok)
        acc = by_dir.setdefault(f.parent, ([], []))
        acc[0].extend(ps)
        acc[1].extend(rs)

    failed = 0
    for d, (ps, rs) in by_dir.items():
        ids = [p["passage_id"] for p in ps]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"{d}: duplicate passage_ids")
        (d / "passages.jsonl").write_text("".join(json.dumps(p) + "\n" for p in ps))
        (d / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        (d / "passages_meta.json").write_text(json.dumps(
            {"version": PASSAGES_VERSION, "tokenizer": BASE_MODEL, "files": sorted({r["file"] for r in rs})},
            indent=2))
        bad = [r for r in rs if not r["ok"]]
        failed += len(bad)
        ch = Counter(p["channel"] for p in ps)
        toks = sorted(p["n_tokens"] for p in ps)
        print(f"{d}: {len(rs)} rollouts ({len(bad)} skipped: render parity failed), {len(ps)} passages "
              f"{dict(ch)}; tokens/passage median {toks[len(toks) // 2] if toks else 0}, max "
              f"{toks[-1] if toks else 0}; inexact {sum(not p['exact'] for p in ps)}")
        for r in bad:
            print(f"  skipped {r['task']} {r['sample_id']} ep{r['epoch']}: "
                  f"{r.get('render_error') or 'calls ' + str(r.get('failed_calls'))}")
    return 1 if failed else 0


if __name__ == "__main__":
    if main():
        sys.exit(1)
