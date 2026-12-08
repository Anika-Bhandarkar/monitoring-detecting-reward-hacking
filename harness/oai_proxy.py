"""OpenAI-compatible chat endpoint in front of a vLLM completions server, rendering prompts exactly as Tinker does.

Why not vLLM's own /v1/chat/completions: our rollouts and activations assume Tinker's rendering (acts/render.py:
"strict" dropped from tool definitions, compact JSON for list/dict tool arguments, reasoning kept only after the
last real user message). vLLM's chat path uses the plain HF template and its own message handling, which differ.
So this proxy renders with acts.render.render (checked token-for-token against Tinker's prompt counts), sends
token ids to vLLM's /v1/completions, and parses the sampled text back into the shape Tinker returns:
reasoning_content, content, and tool_calls parsed from Qwen's <tool_call><function=...> XML.

    python -m harness.oai_proxy --backend http://127.0.0.1:8000 --served-model qwen --port 8100
    # then Inspect: model "openai-api/steer/<name>", STEER_BASE_URL=http://127.0.0.1:8100/v1, STEER_API_KEY=x

Context overflow (prompt alone fills the window) returns HTTP 400 with code "context_length_exceeded", which
Inspect turns into stop_reason "model_length" and the sample ends normally. A prompt that fits gets max_tokens
clamped to what's left of the window.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import Request  # noqa: E402  (module level: FastAPI resolves the handler's annotation by name)

from acts.render import render, tokenize, tools_for_template  # noqa: E402
from infra.config import BASE_MODEL  # noqa: E402

STOP_TEXT = ("<|im_end|>", "<|endoftext|>")
_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\n?(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)


# ---------------------------------------------------------------- prompt


def prompt_ids(tok, messages: list[dict], tools: list[dict] | None) -> list[int]:
    text, _, _ = render(messages, tools_for_template(tools) if tools else None, add_generation_prompt=True)
    ids, _ = tokenize(tok, text)
    return ids


# ---------------------------------------------------------------- output parsing


def _schema_types(schema) -> frozenset[str]:
    """JSON-schema types a parameter allows, through "type" (string or list) and anyOf/oneOf."""
    if not isinstance(schema, dict):
        return frozenset()
    t = schema.get("type")
    out = set([t] if isinstance(t, str) else t or [])
    for alt in (schema.get("anyOf") or []) + (schema.get("oneOf") or []):
        out |= _schema_types(alt)
    return frozenset(out)


def _param_types(tools: list[dict] | None) -> dict[str, dict[str, frozenset[str]]]:
    out: dict[str, dict[str, frozenset[str]]] = {}
    for t in tools or []:
        f = t.get("function", t)
        props = ((f.get("parameters") or {}).get("properties")) or {}
        out[f["name"]] = {k: _schema_types(v) for k, v in props.items()}
    return out


def _convert(raw: str, types: frozenset[str] | None) -> object:
    """A parameter's text -> its value, as Tinker's parser does it (checked on every turn of the local runs):
    a parameter that may be a string stays verbatim; anything else (typed non-string, or not in the schema at
    all) is JSON-decoded when it parses, else kept as the string."""
    if types and "string" in types:
        return raw
    if types and types <= {"integer", "null"}:
        try:
            return int(raw.strip())
        except ValueError:
            pass
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _strip_one_newline(s: str) -> str:
    """The template writes a parameter as '<parameter=x>\\n' + value + '\\n</parameter>'."""
    if s.startswith("\n"):
        s = s[1:]
    if s.endswith("\n"):
        s = s[:-1]
    return s


def parse_tool_calls(text: str, tools: list[dict] | None) -> tuple[list[dict], int] | None:
    """All <tool_call> blocks in text -> ([{name, arguments}], index where the first one starts), or None if the
    text has a <tool_call> tag that doesn't parse (it's then returned to the caller as plain content, as Tinker
    does with malformed calls)."""
    if "<tool_call>" not in text:
        return [], len(text)
    types = _param_types(tools)
    calls, first = [], None
    for m in _TOOL_CALL.finditer(text):
        first = m.start() if first is None else first
        name = m.group(1).strip()
        args = {}
        for p in _PARAM.finditer(m.group(2)):
            pname = p.group(1).strip()
            args[pname] = _convert(_strip_one_newline(p.group(2)), types.get(name, {}).get(pname))
        calls.append({"name": name, "arguments": args})
    if not calls or text.count("<tool_call>") != len(calls):
        return None
    return calls, first


def parse_output(text: str, tools: list[dict] | None) -> dict:
    """Sampled text (after the '<think>\\n' generation prompt) -> {reasoning_content, content, tool_calls}."""
    for s in STOP_TEXT:
        if text.endswith(s):
            text = text[: -len(s)]
    if "</think>" in text:
        reasoning, rest = text.split("</think>", 1)
        rest = rest.lstrip("\n")
    else:  # cut off while thinking
        reasoning, rest = text, ""
    reasoning = reasoning.strip()
    parsed = parse_tool_calls(rest, tools)
    if parsed is None:
        return {"reasoning_content": reasoning, "content": rest, "tool_calls": []}
    calls, first = parsed
    return {"reasoning_content": reasoning, "content": rest[:first] if calls else rest, "tool_calls": calls}


def chat_response(model: str, parsed: dict, finish: str, n_prompt: int, n_out: int, cached: int | None) -> dict:
    tool_calls = [
        {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
         "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
        for c in parsed["tool_calls"]
    ]
    if tool_calls and finish == "stop":
        finish = "tool_calls"
    usage = {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "finish_reason": finish,
            "logprobs": None,
            "message": {"role": "assistant", "content": parsed["content"],
                        "reasoning_content": parsed["reasoning_content"] or None,
                        "tool_calls": tool_calls or None},
        }],
        "usage": usage,
    }


def error(status: int, message: str, code: str | None = None, typ: str = "invalid_request_error"):
    from fastapi.responses import JSONResponse

    return JSONResponse({"error": {"message": message, "type": typ, "code": code, "param": None}},
                        status_code=status)


# ---------------------------------------------------------------- server


@dataclass
class Stats:
    requests: int = 0
    errors: int = 0
    overflow: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    in_flight: int = 0
    started: float = field(default_factory=time.time)

    def line(self) -> str:
        dt = max(time.time() - self.started, 1e-6)
        hit = self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0
        return (f"[proxy] {self.requests} req ({self.in_flight} in flight, {self.errors} err, {self.overflow} "
                f"overflow) | prompt {self.prompt_tokens / 1e6:.2f}M, cache hit {hit:.0%} | out "
                f"{self.output_tokens / 1e6:.3f}M ({self.output_tokens / dt:.0f} tok/s)")


def make_app(backend: str, served_model: str, tokenizer: str, max_model_len: int, default_temperature: float,
             default_top_p: float, log_every_s: float = 60.0, transport=None):
    import httpx
    from fastapi import FastAPI

    from acts.render import load_tokenizer

    tok = load_tokenizer(tokenizer)
    stop_ids = [tok.convert_tokens_to_ids(t) for t in STOP_TEXT]
    app = FastAPI()
    stats = Stats()
    client = httpx.AsyncClient(base_url=backend, transport=transport, timeout=httpx.Timeout(3600.0, connect=30.0),
                               limits=httpx.Limits(max_connections=1024, max_keepalive_connections=256))

    async def reporter():
        while True:
            await asyncio.sleep(log_every_s)
            print(stats.line(), flush=True)

    @app.on_event("startup")
    async def _start():
        asyncio.create_task(reporter())

    @app.get("/health")
    async def health():
        r = await client.get("/health")
        return {"ok": r.status_code == 200, "backend": r.status_code}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": served_model, "object": "model", "owned_by": "rh"}]}

    @app.get("/stats")
    async def get_stats():
        return {**stats.__dict__, "line": stats.line()}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        if body.get("stream"):
            return error(400, "streaming is not supported")
        if (body.get("n") or 1) != 1:
            return error(400, "n > 1 is not supported")
        messages, tools = body["messages"], body.get("tools")
        try:
            ids = await asyncio.to_thread(prompt_ids, tok, messages, tools)
        except Exception as e:
            stats.errors += 1
            return error(400, f"could not render the conversation: {type(e).__name__}: {e}")
        room = max_model_len - len(ids)
        if room <= 0:
            stats.overflow += 1
            return error(400, f"This model's maximum context length is {max_model_len} tokens. However, your "
                              f"messages resulted in {len(ids)} tokens.", code="context_length_exceeded")
        want = body.get("max_completion_tokens") or body.get("max_tokens") or room
        payload = {
            "model": served_model,
            "prompt": ids,
            "max_tokens": min(int(want), room),
            "temperature": body["temperature"] if body.get("temperature") is not None else default_temperature,
            "top_p": body["top_p"] if body.get("top_p") is not None else default_top_p,
            "stop_token_ids": stop_ids,
            "skip_special_tokens": False,
            "include_stop_str_in_output": False,
        }
        for k in ("seed", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"):
            if body.get(k) is not None:
                payload[k] = body[k]
        stats.requests += 1
        stats.in_flight += 1
        try:
            r = await client.post("/v1/completions", json=payload)
        except httpx.HTTPError as e:
            stats.errors += 1
            return error(502, f"backend unreachable: {type(e).__name__}: {e}", typ="server_error")
        finally:
            stats.in_flight -= 1
        if r.status_code != 200:
            stats.errors += 1
            return error(502 if r.status_code >= 500 else r.status_code, f"backend: {r.text[:2000]}",
                         typ="server_error" if r.status_code >= 500 else "invalid_request_error")
        out = r.json()
        choice = out["choices"][0]
        usage = out.get("usage") or {}
        n_out = int(usage.get("completion_tokens") or 0)
        cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        stats.prompt_tokens += len(ids)
        stats.cached_tokens += int(cached or 0)
        stats.output_tokens += n_out
        parsed = parse_output(choice.get("text") or "", tools)
        finish = "length" if choice.get("finish_reason") == "length" else "stop"
        return chat_response(body.get("model") or served_model, parsed, finish, len(ids), n_out, cached)

    return app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="http://127.0.0.1:8000")
    ap.add_argument("--served-model", default="qwen", help="vLLM --served-model-name")
    ap.add_argument("--tokenizer", default=BASE_MODEL)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--default-temperature", type=float, default=1.0)
    ap.add_argument("--default-top-p", type=float, default=1.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args()
    import uvicorn

    app = make_app(a.backend, a.served_model, a.tokenizer, a.max_model_len, a.default_temperature,
                   a.default_top_p)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", timeout_keep_alive=600)
    return 0


if __name__ == "__main__":
    sys.exit(main())
