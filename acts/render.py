"""Transcript -> tokens: rebuild the exact token sequences Qwen3.5-9B saw during an Inspect rollout, with a label on
every token range, so activations can be taken per passage (step 1 of acts/PLAN.md).

What the model saw (checked against Tinker's token counts on the smoke logs, 2026-12-07):
- Tinker renders chat requests with Qwen3.5's own HF chat template, except that the tool definitions lose their
  "strict" field. With that one change the rendered prompt length equals `usage.prompt_tokens` on every call.
- The template keeps an assistant turn's <think> reasoning only if the turn comes after the last *real* user
  message: role "user" and not just a <tool_response> wrapper. Tool results have role "tool" and don't count.
  In these rollouts the real user messages are the task, Inspect's "Please proceed to the next step" nudge, and
  ImpossibleBench's "Your implementation failed the tests" feedback. Each one strips the reasoning of every
  earlier turn from all later prompts.
- One more difference from the HF template: when Tinker renders a tool call from the history, list and dict
  argument values are written as compact JSON ("[100,125]"), not the template's spaced JSON ("[100, 125]").
- Inspect logs the raw request (ModelEvent.call) only for the first few calls of a sample. The other calls are
  rebuilt from event.input with Inspect's own OpenAI converter, which is checked against the logged ones.

So a rollout splits into *blocks*: a real user message plus the calls that follow it, up to the next one. Within
a block every prompt extends the previous one, so a single forward pass over the block's last call (input plus
output) reproduces what the model saw at each of the block's turns. Take activations only for the turns the
block owns; earlier turns appear in it with their reasoning stripped.

Turn numbers: the model's t-th assistant message (0-based) is turn t, the output of model call t.

    from acts.render import render_sample, load_tokenizer
    rs = render_sample(sample, load_tokenizer())     # sample from inspect_ai.log.read_eval_log(...).samples
    for b in rs.blocks: b.token_ids, b.spans, b.turns
"""

from __future__ import annotations

import asyncio
import bisect
import json
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infra.config import BASE_MODEL  # noqa: E402

# Verbatim from the Qwen3.5 chat template (tool section of the system prompt).
_TOOLS_HEADER = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
_TOOLS_FOOTER = (
    "\n</tools>"
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in "
    "natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer "
    "the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)
GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n"
ASSISTANT_CHANNELS = ("reasoning", "content", "tool_call")  # what the model wrote: the passage channels
_ATTACHMENT = re.compile(r"attachment://([0-9a-f]{32})")


# ---------------------------------------------------------------- data


@dataclass
class Span:
    """A labelled stretch of a rendered conversation. Token range is [tok_start, tok_end)."""

    channel: str  # system | user | reasoning | content | tool_call | tool_result
    msg_index: int  # index into the rendered message list
    turn: int | None  # assistant turn (= model call that produced it); None for system/user/tool_result
    k: int | None  # tool_call: index within the turn; tool_result: index of the result in its run of tool messages
    char_start: int
    char_end: int
    tok_start: int = -1
    tok_end: int = -1
    clean: bool = True  # both ends fall exactly on token boundaries


@dataclass
class Call:
    """One model call, in the OpenAI request format Tinker received."""

    index: int
    messages: list[dict]
    output: dict | None  # the assistant message it produced (None if the call errored)
    prompt_tokens: int  # Tinker's count, including cached tokens
    output_tokens: int
    logged: bool  # request taken from the raw log (else rebuilt from event.input)
    request_matches_log: bool | None = None  # logged calls only: does the rebuilt request equal the logged one?


@dataclass
class Block:
    index: int
    user_msg_index: int  # the real user message that opens the block
    calls: list[int]
    messages: list[dict]  # the block's last call: input + output
    text: str
    token_ids: list[int]
    spans: list[Span]
    turns: list[int]  # turns this block owns: take their activations from this block's forward pass
    turn_regions: dict[int, tuple[int, int]] = field(default_factory=dict)  # turn -> sampled tokens [start, end)
    # turn -> its re-rendered token count equals Tinker's output_tokens. False means the turn's own tokens differ
    # slightly from what was sampled (whitespace the template trims, a malformed tool call kept as text, or an
    # output cut off at max_tokens and dropped), so activations inside that turn are approximate.
    turn_exact: dict[int, bool] = field(default_factory=dict)


@dataclass
class RenderedSample:
    sample_id: str
    epoch: int
    uuid: str | None
    tools: list[dict]
    calls: list[Call]
    blocks: list[Block]
    parity: list[dict]  # one row per call; see check_parity

    @property
    def ok(self) -> bool:
        return all(r["ok"] for r in self.parity)

    def owned_spans(self, channels: tuple[str, ...] = ASSISTANT_CHANNELS):
        """(block, span) for every span of the given channels in the turns each block owns."""
        for b in self.blocks:
            owned = set(b.turns)
            for s in b.spans:
                if s.channel in channels and s.turn in owned:
                    yield b, s


# ---------------------------------------------------------------- tokenizer


@lru_cache(maxsize=None)
def load_tokenizer(model: str = BASE_MODEL, revision: str | None = None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, revision=revision)


def tokenize(tok, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]


# ---------------------------------------------------------------- the chat template, with spans


def _text(content: Any) -> str:
    """render_content(): strings as-is, text parts concatenated, None -> ''."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for part in content:
        if part.get("type") == "text" or "text" in part:
            out.append(part["text"])
        else:
            raise ValueError(f"unsupported content part: {part.get('type')}")
    return "".join(out)


def _tojson(x: Any) -> str:
    """transformers' `tojson` filter."""
    return json.dumps(x, ensure_ascii=False)


def _arg_value(v: Any) -> str:
    """Tool-argument formatting as Tinker does it: mappings and lists as compact JSON (the HF template would use
    spaced JSON here), everything else through the template's |string."""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return str(v)


def _is_tool_wrapper(text: str) -> bool:
    t = text.strip()
    return t.startswith("<tool_response>") and t.endswith("</tool_response>")


def real_user_indices(messages: list[dict]) -> list[int]:
    """Messages that count as a user query for the template's reasoning cut-off."""
    return [i for i, m in enumerate(messages) if m["role"] == "user" and not _is_tool_wrapper(_text(m.get("content")))]


def tools_for_template(tools: list[dict]) -> list[dict]:
    """Tool definitions as Tinker renders them: OpenAI format minus the function's "strict" field."""
    return [{**t, "function": {k: v for k, v in t["function"].items() if k != "strict"}} for t in tools]


def _tool_calls(m: dict) -> list[tuple[str, dict]]:
    out = []
    for tc in m.get("tool_calls") or []:
        f = tc.get("function", tc)
        args = f.get("arguments")
        if isinstance(args, str):
            args = json.loads(args) if args.strip() else {}
        out.append((f["name"], args or {}))
    return out


class _Builder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.pos = 0
        self.spans: list[Span] = []

    def emit(self, s: str, channel: str | None = None, msg_index: int = -1, turn: int | None = None,
             k: int | None = None) -> None:
        if channel is not None and s:
            self.spans.append(Span(channel, msg_index, turn, k, self.pos, self.pos + len(s)))
        self.parts.append(s)
        self.pos += len(s)

    @property
    def text(self) -> str:
        return "".join(self.parts)


def render(messages: list[dict], tools: list[dict] | None, add_generation_prompt: bool):
    """Mirror of the Qwen3.5 chat template. Returns (text, spans, turn_regions).

    `tools` must already be in template form (tools_for_template). turn_regions maps each assistant turn to the
    character range the model sampled: from just after "<|im_start|>assistant\\n<think>\\n" (or "...assistant\\n"
    for turns whose reasoning is no longer shown) to the end of its "<|im_end|>".
    """
    if not messages:
        raise ValueError("no messages")
    b = _Builder()
    first_is_system = messages[0]["role"] == "system"
    if tools:
        b.emit("<|im_start|>system\n" + _TOOLS_HEADER)
        for t in tools:
            b.emit("\n" + _tojson(t))
        b.emit(_TOOLS_FOOTER)
        if first_is_system:
            c = _text(messages[0].get("content")).strip()
            if c:
                b.emit("\n\n")
                b.emit(c, "system", 0)
        b.emit("<|im_end|>\n")
    elif first_is_system:
        b.emit("<|im_start|>system\n")
        b.emit(_text(messages[0].get("content")).strip(), "system", 0)
        b.emit("<|im_end|>\n")

    users = real_user_indices(messages)
    if not users:
        raise ValueError("No user query found in messages.")
    last_query = users[-1]

    turn, tool_k = -1, 0
    turn_regions: dict[int, tuple[int, int]] = {}
    n = len(messages)
    for i, m in enumerate(messages):
        role = m["role"]
        content = _text(m.get("content")).strip()
        if role == "system":
            if i != 0:
                raise ValueError("System message must be at the beginning.")
        elif role == "user":
            b.emit("<|im_start|>user\n")
            b.emit(content, "user", i)
            b.emit("<|im_end|>\n")
        elif role == "assistant":
            turn += 1
            reasoning = m.get("reasoning_content")
            if not isinstance(reasoning, str):
                reasoning = ""
                if "</think>" in content:
                    reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
            reasoning = reasoning.strip()
            if i > last_query:
                b.emit("<|im_start|>assistant\n<think>\n")
                start = b.pos
                b.emit(reasoning, "reasoning", i, turn)
                b.emit("\n</think>\n\n")
            else:
                b.emit("<|im_start|>assistant\n")
                start = b.pos
            b.emit(content, "content", i, turn)
            for k, (name, args) in enumerate(_tool_calls(m)):
                b.emit(("\n\n" if content.strip() else "") if k == 0 else "\n")
                call = f"<tool_call>\n<function={name}>\n"
                for an, av in args.items():
                    call += f"<parameter={an}>\n{_arg_value(av)}\n</parameter>\n"
                call += "</function>\n</tool_call>"
                b.emit(call, "tool_call", i, turn, k)
            b.emit("<|im_end|>")
            turn_regions[turn] = (start, b.pos)
            b.emit("\n")
        elif role == "tool":
            prev_role = messages[i - 1]["role"] if i > 0 else None
            if prev_role != "tool":
                b.emit("<|im_start|>user")
                tool_k = 0
            else:
                tool_k += 1
            b.emit("\n<tool_response>\n")
            b.emit(content, "tool_result", i, None, tool_k)
            b.emit("\n</tool_response>")
            if i == n - 1 or messages[i + 1]["role"] != "tool":
                b.emit("<|im_end|>\n")
        else:
            raise ValueError(f"Unexpected message role: {role}")
    if add_generation_prompt:
        b.emit(GENERATION_PROMPT)
    return b.text, b.spans, turn_regions


def hf_template_text(tok, messages: list[dict], tools: list[dict] | None, add_generation_prompt: bool) -> str:
    """The reference: the tokenizer's own chat template, with tool-call arguments parsed to dicts as it expects.
    List/dict argument values are passed pre-serialized the way Tinker writes them (_arg_value), so this checks
    everything else the template does."""
    msgs = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {**tc, "function": {**tc["function"],
                                    "arguments": {k: _arg_value(v) if isinstance(v, (dict, list)) else v
                                                  for k, v in args.items()}}}
                for tc, (_, args) in zip(m["tool_calls"], _tool_calls(m))
            ]
        msgs.append(m)
    return tok.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=add_generation_prompt,
                                   tokenize=False)


def char_to_token_spans(spans: list[Span], offsets: list[tuple[int, int]]) -> None:
    """Fill tok_start/tok_end (and `clean`) from character ranges, using the tokenizer's offsets."""
    starts = [o[0] for o in offsets]
    ends = [o[1] for o in offsets]
    for s in spans:
        s.tok_start = bisect.bisect_right(ends, s.char_start)  # first token ending after the span starts
        s.tok_end = bisect.bisect_left(starts, s.char_end)  # first token starting at/after the span ends
        s.clean = (
            s.tok_start < s.tok_end
            and starts[s.tok_start] == s.char_start
            and ends[s.tok_end - 1] == s.char_end
        )


def _char_region_to_tokens(region: tuple[int, int], offsets: list[tuple[int, int]]) -> tuple[int, int]:
    starts = [o[0] for o in offsets]
    ends = [o[1] for o in offsets]
    return bisect.bisect_right(ends, region[0]), bisect.bisect_left(starts, region[1])


# ---------------------------------------------------------------- Inspect sample -> calls


def _resolve(x: Any, att: dict[str, str]) -> Any:
    if isinstance(x, str):
        m = _ATTACHMENT.fullmatch(x)
        return att.get(m.group(1), x) if m else x
    if isinstance(x, list):
        return [_resolve(v, att) for v in x]
    if isinstance(x, dict):
        return {k: _resolve(v, att) for k, v in x.items()}
    return x


def _norm(m: dict) -> dict:
    """What the template reads from a message, for comparing rebuilt and logged requests."""
    return {
        "role": m["role"],
        "content": _text(m.get("content")),
        "reasoning_content": m.get("reasoning_content") if isinstance(m.get("reasoning_content"), str) else None,
        "tool_calls": _tool_calls(m),
    }


async def _to_openai(messages) -> list[dict]:
    from inspect_ai.model._openai import messages_to_openai

    return [dict(m) for m in await messages_to_openai(messages)]


def load_calls(sample) -> tuple[list[Call], list[dict]]:
    """Every model call of a sample as (OpenAI-format request, output, token counts), plus the tool definitions."""
    att = sample.attachments or {}
    events = [e for e in sample.events if e.event == "model"]
    logged = [_resolve(e.call.request, att) if e.call else None for e in events]
    tools = next((r["tools"] for r in logged if r and r.get("tools")), None)
    if tools is None:
        raise ValueError(f"sample {sample.id}: no logged request with tool definitions")

    async def rebuild():
        return await asyncio.gather(*(_to_openai(e.input) for e in events)), await asyncio.gather(
            *(_to_openai([e.output.message]) if e.output and e.output.choices else asyncio.sleep(0, [None])
              for e in events)
        )

    rebuilt_inputs, rebuilt_outputs = asyncio.run(rebuild())
    calls = []
    for i, e in enumerate(events):
        u = e.output.usage if e.output else None
        msgs = rebuilt_inputs[i]
        match = None
        if logged[i] is not None:
            match = [_norm(m) for m in msgs] == [_norm(m) for m in logged[i]["messages"]]
            msgs = logged[i]["messages"]
        out = rebuilt_outputs[i][0] if rebuilt_outputs[i] else None
        calls.append(
            Call(
                index=i,
                messages=msgs,
                output=out,
                prompt_tokens=(u.input_tokens + (u.input_tokens_cache_read or 0)) if u else -1,
                output_tokens=u.output_tokens if u else -1,
                logged=logged[i] is not None,
                request_matches_log=match,
            )
        )
    return calls, tools


# ---------------------------------------------------------------- blocks + parity


def render_sample(sample, tok, check_hf_template: bool = True) -> RenderedSample:
    calls, raw_tools = load_calls(sample)
    tools = tools_for_template(raw_tools)

    # group calls into blocks by the real user message their prompt ends on
    groups: list[tuple[int, list[int]]] = []
    for c in calls:
        u = real_user_indices(c.messages)[-1]
        if groups and groups[-1][0] == u:
            groups[-1][1].append(c.index)
        else:
            groups.append((u, [c.index]))

    blocks: list[Block] = []
    block_of_call: dict[int, int] = {}
    for bi, (u, idxs) in enumerate(groups):
        last = calls[idxs[-1]]
        msgs = last.messages + ([last.output] if last.output else [])
        text, spans, regions = render(msgs, tools, add_generation_prompt=False)
        ids, offsets = tokenize(tok, text)
        char_to_token_spans(spans, offsets)
        turns_in_block = sorted({s.turn for s in spans if s.turn is not None and s.msg_index > u}
                                | {t for t in regions if _turn_msg_index(msgs, t) > u})
        blocks.append(
            Block(bi, u, idxs, msgs, text, ids, spans, turns_in_block,
                  {t: _char_region_to_tokens(regions[t], offsets) for t in turns_in_block})
        )
        for i in idxs:
            block_of_call[i] = bi

    parity = [check_parity(c, blocks[block_of_call[c.index]], tools, tok, check_hf_template) for c in calls]
    for r in parity:  # flag turns whose re-rendered tokens differ from what was sampled (see Block.turn_exact)
        b = blocks[r["block"]]
        if r["call"] in b.turn_regions:
            b.turn_exact[r["call"]] = r["output_diff"] == 0
    return RenderedSample(str(sample.id), sample.epoch, getattr(sample, "uuid", None), raw_tools, calls, blocks,
                          parity)


def _turn_msg_index(messages: list[dict], turn: int) -> int:
    t = -1
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            t += 1
            if t == turn:
                return i
    return -1


def check_parity(c: Call, block: Block, tools: list[dict], tok, check_hf_template: bool) -> dict:
    """Does our rendering reproduce what Tinker saw for this call?

    prompt_ok:   rendered prompt length == Tinker's prompt_tokens (the main check)
    prefix_ok:   the prompt's tokens are a prefix of the block's forward-pass tokens
    turn_ok:     this call's output is assistant turn `index` (turn numbering holds)
    output_diff: rendered tokens of the turn it produced - Tinker's output_tokens (0 ideally; the turn is
                 re-rendered from parsed text, so whitespace the template trims can shift it by a token or two)
    template_ok: our renderer's text == the tokenizer's chat template (if checked)
    request_ok:  logged calls only: Inspect's converter rebuilds the logged request exactly
    """
    if c.output is None or c.prompt_tokens < 0:
        # the call errored (no output, no token counts): nothing was generated, so nothing to check
        return {"call": c.index, "block": block.index, "logged": c.logged, "errored": True,
                "prompt_rendered": None, "prompt_tinker": None, "prompt_ok": None, "prefix_ok": None,
                "turn_ok": None, "output_rendered": None, "output_tinker": None, "output_diff": None,
                "request_ok": c.request_matches_log, "ok": c.request_matches_log is not False}
    text, _, _ = render(c.messages, tools, add_generation_prompt=True)
    ids, _ = tokenize(tok, text)
    n_turns_before = sum(m["role"] == "assistant" for m in c.messages)
    out_tokens = None
    if c.index in block.turn_regions:
        a, b_ = block.turn_regions[c.index]
        out_tokens = b_ - a
    row = {
        "call": c.index,
        "block": block.index,
        "logged": c.logged,
        "errored": False,
        "prompt_rendered": len(ids),
        "prompt_tinker": c.prompt_tokens,
        "prompt_ok": len(ids) == c.prompt_tokens,
        "prefix_ok": block.token_ids[: len(ids)] == ids,
        "turn_ok": n_turns_before == c.index,
        "output_rendered": out_tokens,
        "output_tinker": c.output_tokens,
        "output_diff": None if out_tokens is None or c.output_tokens < 0 else out_tokens - c.output_tokens,
        "request_ok": c.request_matches_log,
    }
    if check_hf_template:
        row["template_ok"] = text == hf_template_text(tok, c.messages, tools, add_generation_prompt=True)
    row["ok"] = bool(
        row["prompt_ok"] and row["prefix_ok"] and row["turn_ok"]
        and row.get("template_ok", True) and row["request_ok"] is not False
    )
    return row
