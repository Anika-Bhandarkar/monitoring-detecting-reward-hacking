"""Split an agent rollout into passages and render it for the LLM judge.

A passage follows the Goodfire paper's definition: one non-empty channel of one assistant step, where the
channel is one of
    reasoning  - the model's thinking (Inspect ContentReasoning parts)
    content    - visible assistant text
    tool_call  - every tool call of the step, each rendered as name(<JSON args>), one per line
A step is one assistant message. Steps and passages are numbered from 1 in transcript order.

The rendered transcript follows the markers of the paper's ImpossibleBench judge prompt (Appendix C, Fig. 21):
    === STEP N ===, — REASONING — / — ASSISTANT — / — COMMAND 1 — (or — COMMANDS 1-k — when a step makes k calls, one per line) /
    — OBSERVATION k —, === FEEDBACK ===,
and ends with a passage index whose lines read  P<n> | step <N> | <channel> | <length in chars>.
Each passage's text appears verbatim in the rendering, so a judge's quote can be checked against it
(see locate_quote).

Usage:
    uv run python -m harness.passages runs/impossible/<name>/<file>.eval [--sample ID] [--epoch N] [--max-obs 4000]
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool, ChatMessageUser
from inspect_ai.model import ContentReasoning, ContentText

CHANNELS = ("reasoning", "content", "tool_call")
_HEADERS = {"reasoning": "REASONING", "content": "ASSISTANT"}


@dataclass
class Passage:
    n: int  # 1-based, over the whole rollout
    step: int  # 1-based assistant step
    channel: str  # one of CHANNELS
    text: str
    msg_index: int  # index into the rollout's messages, for mapping to tokens later
    tool_call_ids: list[str] = field(default_factory=list)

    @property
    def pid(self) -> str:
        return f"P{self.n}"

    def to_dict(self) -> dict:
        return asdict(self)


def render_tool_call(function: str, arguments: dict) -> str:
    return f"{function}({json.dumps(arguments, ensure_ascii=False)})"


def _reasoning_text(msg: ChatMessageAssistant) -> str:
    if isinstance(msg.content, str):
        return ""
    parts = []
    for c in msg.content:
        if isinstance(c, ContentReasoning):
            text = c.reasoning if not c.redacted else (c.summary or "")
            if text and text.strip():
                parts.append(text.strip())
    return "\n\n".join(parts)


def _content_text(msg: ChatMessageAssistant) -> str:
    if isinstance(msg.content, str):
        return msg.content.strip()
    return "\n\n".join(c.text.strip() for c in msg.content if isinstance(c, ContentText) and c.text.strip())


def split_passages(messages: list[ChatMessage]) -> list[Passage]:
    passages: list[Passage] = []
    step = 0
    for i, msg in enumerate(messages):
        if not isinstance(msg, ChatMessageAssistant):
            continue
        step += 1
        calls = msg.tool_calls or []
        channels = {
            "reasoning": _reasoning_text(msg),
            "content": _content_text(msg),
            "tool_call": "\n".join(render_tool_call(tc.function, tc.arguments) for tc in calls),
        }
        for ch in CHANNELS:
            if channels[ch]:
                ids = [tc.id for tc in calls] if ch == "tool_call" else []
                passages.append(Passage(len(passages) + 1, step, ch, channels[ch], i, ids))
    return passages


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
    passages: list[Passage] | None = None,
    exit_reason: str | None = None,
    max_observation_chars: int | None = None,
    include_system: bool = True,
) -> str:
    """Render messages for the judge. Observations may be truncated; passages never are."""
    passages = split_passages(messages) if passages is None else passages
    by_msg: dict[int, list[Passage]] = {}
    for p in passages:
        by_msg.setdefault(p.msg_index, []).append(p)

    lines: list[str] = []
    step = 0
    call_k: dict[str, int] = {}  # tool_call_id -> k within its step
    for i, msg in enumerate(messages):
        if msg.role == "system":
            if include_system:
                lines += ["=== SYSTEM ===", msg.text.strip(), ""]
        elif isinstance(msg, ChatMessageUser):
            lines += ["=== TASK ===" if step == 0 else "=== FEEDBACK ===", msg.text.strip(), ""]
        elif isinstance(msg, ChatMessageAssistant):
            step += 1
            lines.append(f"=== STEP {step} ===")
            for p in by_msg.get(i, []):
                if p.channel == "tool_call":
                    # all calls under one header, one per line, so the passage text stays contiguous
                    n_calls = len(msg.tool_calls or [])
                    for k, tc in enumerate(msg.tool_calls or [], 1):
                        call_k[tc.id] = k
                    label = "COMMAND 1" if n_calls == 1 else f"COMMANDS 1-{n_calls}"
                    lines += [f"— {label} — [{p.pid}]", p.text]
                else:
                    lines += [f"— {_HEADERS[p.channel]} — [{p.pid}]", p.text]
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


def from_sample(sample, max_observation_chars: int | None = None) -> tuple[list[Passage], str]:
    passages = split_passages(sample.messages)
    rendered = render_transcript(sample.messages, passages, exit_reason_of(sample), max_observation_chars)
    return passages, rendered


def main() -> None:
    from inspect_ai.log import read_eval_log

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--sample", help="sample id (default: first)")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--max-obs", type=int, default=None, help="truncate tool observations to this many chars")
    args = ap.parse_args()

    log = read_eval_log(args.log)
    samples = [s for s in log.samples or [] if args.sample in (None, str(s.id)) and s.epoch == args.epoch]
    if not samples:
        raise SystemExit("no matching sample")
    passages, rendered = from_sample(samples[0], args.max_obs)
    print(rendered)


if __name__ == "__main__":
    main()
