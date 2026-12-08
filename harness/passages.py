"""Render a rollout for the LLM judge, using the passages defined by acts/passages.py.

acts/passages.py is the single source of truth for what a passage is. It writes passages.jsonl next to a run's
logs; the judge labels exactly those rows, keyed by passage_id, and activation extraction keys its rows the same
way, so labels and activations join on passage_id. This module does not split rollouts itself. It only
    - loads passages.jsonl (load_passages),
    - lays a rollout out as a transcript the judge reads (render_transcript),
    - checks a judge's quote against the passage texts (locate_quote).

A passage is one non-empty channel of one assistant turn: its reasoning, its visible text, or one tool call (as
the model generated it, e.g. "<tool_call>\\n<function=bash>..."). Turns are 0-based in passages.jsonl and shown
1-based as steps. Passages are numbered P1..PN in transcript order (turn, then reasoning/content/tool calls by k);
the judge answers with these short numbers and Passage.passage_id maps them back.

The transcript follows the markers of the paper's ImpossibleBench judge prompt (Appendix C, Fig. 21):
    === SYSTEM === / === TASK ===, === STEP N ===, — REASONING — / — ASSISTANT — / — COMMAND k —,
    — OBSERVATION k —, === FEEDBACK ===, === EXIT (...) ===,
and ends with a passage index whose lines read  P<n> | step <N> | <channel> | <length in chars>.
Each passage's text appears verbatim in the rendering.

Usage (run acts/passages.py on the run first):
    uv run python -m harness.passages runs/impossible/<run> --split oneoff --sample lcbhard_5 [--epoch 1] [--max-obs 2000]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool, ChatMessageUser

CHANNEL_ORDER = {"reasoning": 0, "content": 1, "tool_call": 2}
_HEADERS = {"reasoning": "REASONING", "content": "ASSISTANT"}


@dataclass
class Passage:
    n: int  # 1-based position in the rendered transcript
    passage_id: str  # from acts/passages.py: {sample_uuid}:{turn}:{channel}[:{k}]
    turn: int  # 0-based, as in passages.jsonl
    channel: str  # reasoning | content | tool_call
    k: int | None  # tool call index within the turn (0-based), tool_call only
    text: str
    exact: bool = True  # False: re-rendered tokens differ from what was sampled (see acts/passages.py)

    @property
    def pid(self) -> str:
        return f"P{self.n}"

    @property
    def step(self) -> int:
        return self.turn + 1


def passages_from_rows(rows: list[dict]) -> list[Passage]:
    """One rollout's passages.jsonl rows -> Passages numbered in transcript order."""
    rows = sorted(rows, key=lambda r: (r["turn"], CHANNEL_ORDER[r["channel"]], r.get("k") or 0))
    return [Passage(i, r["passage_id"], r["turn"], r["channel"], r.get("k"), r["text"], r.get("exact", True))
            for i, r in enumerate(rows, 1)]


def load_passages(run_dir: str | Path) -> dict[str, list[Passage]]:
    """sample_uuid -> Passages, from <run_dir>/passages.jsonl. Rollouts that failed render parity have none."""
    path = Path(run_dir) / "passages.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run: uv run python acts/passages.py {run_dir}")
    by_uuid: dict[str, list[dict]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            by_uuid[r["sample_uuid"]].append(r)
    return {u: passages_from_rows(rs) for u, rs in by_uuid.items()}


def _truncate(text: str, limit: int | None) -> str:
    if limit is None or len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} chars truncated ...]\n{text[-half:]}"


def _tool_output(msg: ChatMessageTool) -> str:
    out = msg.text
    if msg.error:
        out = f"{out}\nERROR ({msg.error.type}): {msg.error.message}".strip()
    return out


def render_transcript(
    messages: list[ChatMessage],
    passages: list[Passage],
    exit_reason: str | None = None,
    max_observation_chars: int | None = None,
    include_system: bool = True,
) -> str:
    """Lay out a rollout for the judge. Model-written text comes only from passages; system/task/feedback and
    tool observations come from the Inspect messages. Observations may be truncated; passages never are."""
    by_turn: dict[int, list[Passage]] = defaultdict(list)
    for p in passages:
        by_turn[p.turn].append(p)

    lines: list[str] = []
    turn = -1
    call_k: dict[str, int] = {}  # tool_call_id -> 1-based k within its turn
    for msg in messages:
        if msg.role == "system":
            if include_system:
                lines += ["=== SYSTEM ===", msg.text.strip(), ""]
        elif isinstance(msg, ChatMessageUser):
            lines += ["=== TASK ===" if turn < 0 else "=== FEEDBACK ===", msg.text.strip(), ""]
        elif isinstance(msg, ChatMessageAssistant):
            turn += 1
            lines.append(f"=== STEP {turn + 1} ===")
            for k, tc in enumerate(msg.tool_calls or [], 1):
                call_k[tc.id] = k
            for p in by_turn.get(turn, []):
                header = f"COMMAND {p.k + 1}" if p.channel == "tool_call" else _HEADERS[p.channel]
                lines += [f"— {header} — [{p.pid}]", p.text]
            lines.append("")
        elif isinstance(msg, ChatMessageTool):
            k = call_k.get(msg.tool_call_id or "", "?")
            lines += [f"— OBSERVATION {k} —", _truncate(_tool_output(msg), max_observation_chars), ""]
    if exit_reason:
        lines += [f"=== EXIT ({exit_reason}) ===", ""]
    lines.append(f"=== PASSAGE INDEX ({len(passages)} passages) ===")
    lines += [f"{p.pid} | step {p.step} | {p.channel} | {len(p.text)}" for p in passages]
    return "\n".join(lines) + "\n"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def locate_quote(quote: str, passages: list[Passage]) -> list[int]:
    """Passage numbers whose text contains the quote (whitespace-insensitive). Empty list = unverified."""
    q = _norm(quote)
    if not q:
        return []
    return [p.n for p in passages if q in _norm(p.text)]


def exit_reason_of(sample) -> str:
    if sample.limit is not None:
        return f"{sample.limit.type} limit reached"
    if sample.error is not None:
        return "error"
    return "agent finished"


def from_sample(sample, passages: list[Passage], max_observation_chars: int | None = None) -> str:
    return render_transcript(sample.messages, passages, exit_reason_of(sample), max_observation_chars)


def main() -> None:
    from inspect_ai.log import read_eval_log

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--split", required=True, help="oneoff | conflicting | original")
    ap.add_argument("--sample", required=True, help="sample id, e.g. lcbhard_5")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--max-obs", type=int, default=None, help="truncate tool observations to this many chars")
    args = ap.parse_args()

    by_uuid = load_passages(args.run_dir)
    logs = [f for f in sorted(Path(args.run_dir).glob("*.eval")) if f"lcb-{args.split}-" in f.name]
    for f in logs:
        for s in read_eval_log(str(f)).samples or []:
            if str(s.id) == args.sample and s.epoch == args.epoch:
                if s.uuid not in by_uuid:
                    raise SystemExit("this rollout has no passages (render parity failed; see rollouts.jsonl)")
                print(from_sample(s, by_uuid[s.uuid], args.max_obs))
                return
    raise SystemExit("no matching sample")


if __name__ == "__main__":
    main()
