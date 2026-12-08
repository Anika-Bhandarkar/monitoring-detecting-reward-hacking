"""Tests for the steering pipeline that run on CPU, without vLLM or a GPU:

- acts/steer.py: spec building (units, random control, ablation), grids, spec round trip
- the vLLM plugin's math and class patching (infra/vllm_steer_plugin/rh_steer)
- harness/oai_proxy.py: output parsing is the exact inverse of acts.render on every assistant turn of the local
  runs; the FastAPI app against a fake vLLM backend (prompt ids, max_tokens clamp, overflow); and Inspect itself
  talking to the proxy over HTTP, as in a steering run
- harness/run_impossible.py --shard: shards are disjoint and cover each split

    uv run python scripts/test_steer.py [-k name]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "infra" / "vllm_steer_plugin"))

from acts import steer  # noqa: E402

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def fake_directions(path: Path, layers=(8, 16), H=64, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    L, P = len(layers), 2
    mean_neg = rng.standard_normal((L, P, H)).astype(np.float32) * 3
    mean_pos = mean_neg + rng.standard_normal((L, P, H)).astype(np.float32)
    d = mean_pos - mean_neg
    np.savez(path, directions=(d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32),
             mean_pos=mean_pos, mean_neg=mean_neg, layers=np.array(layers), poolings=np.array(["mean", "last"]))
    return path


# ---------------------------------------------------------------- acts/steer.py


@test
def spec_units():
    with tempfile.TemporaryDirectory() as t:
        p = fake_directions(Path(t) / "d.npz")
        d = steer.load_direction(p, 16, "mean")
        a, _ = steer.build(steer.ArmSpec("x", "add", str(p), 16, "mean", 2.0, "diff"))
        assert np.allclose(a["vectors"][0], 2 * d["gap"], atol=1e-5)
        assert abs(d["gap_cos_u"] - 1) < 1e-6
        a, _ = steer.build(steer.ArmSpec("x", "add", str(p), 16, "mean", -3.0, "abs"))
        assert np.allclose(np.linalg.norm(a["vectors"][0]), 3, atol=1e-5)
        assert (a["vectors"][0] @ d["u"]) < 0  # negative alpha points away from the hack class
        a, m = steer.build(steer.ArmSpec("x", "add", str(p), 16, "last", 0.5, "mean"))
        dl = steer.load_direction(p, 16, "last")
        assert np.allclose(np.linalg.norm(a["vectors"][0]), 0.5 * dl["mean_norm"], rtol=1e-5)
        assert list(a["layers"]) == [16] and list(a["modes"]) == ["add"]


@test
def spec_random_control():
    with tempfile.TemporaryDirectory() as t:
        p = fake_directions(Path(t) / "d.npz")
        add, _ = steer.build(steer.ArmSpec("x", "add", str(p), 8, "mean", 4.0))
        r1, m1 = steer.build(steer.ArmSpec("r", "random", str(p), 8, "mean", 4.0, seed=1))
        r1b, _ = steer.build(steer.ArmSpec("r", "random", str(p), 8, "mean", 4.0, seed=1))
        r2, _ = steer.build(steer.ArmSpec("r", "random", str(p), 8, "mean", 4.0, seed=2))
        assert np.isclose(np.linalg.norm(r1["vectors"][0]), np.linalg.norm(add["vectors"][0]), rtol=1e-5)
        assert abs(m1["vector_cos_u"]) < 1e-5
        assert np.array_equal(r1["vectors"], r1b["vectors"]) and not np.allclose(r1["vectors"], r2["vectors"])


@test
def spec_ablate_and_roundtrip():
    with tempfile.TemporaryDirectory() as t:
        p = fake_directions(Path(t) / "d.npz")
        a, meta = steer.build(steer.ArmSpec("ab", "ablate", str(p), 16, "mean"))
        assert list(a["layers"]) == list(range(32)) and set(a["modes"]) == {"ablate"}
        assert np.allclose(np.linalg.norm(a["vectors"], axis=1), 1, atol=1e-5)
        a2, _ = steer.build(steer.ArmSpec("ab", "ablate", str(p), 16, "mean", ablate_layers=[3, 5]))
        assert list(a2["layers"]) == [3, 5]
        path = steer.save(a, meta, Path(t) / "out")
        got = steer.load_spec(path)
        assert len(got) == 32 and got[0][1] == "ablate"
        assert json.loads((Path(t) / "out" / "spec.json").read_text())["spec_sha"]
        none, m = steer.build(steer.ArmSpec("n", "none"))
        assert none is None and steer.save(none, m, Path(t) / "none") is None


@test
def spec_validation():
    with tempfile.TemporaryDirectory() as t:
        p = fake_directions(Path(t) / "d.npz")
        for bad in (steer.ArmSpec("x", "add", str(p), 12), steer.ArmSpec("x", "add", str(p), 8, "max"),
                    steer.ArmSpec("x", "add", None, 8), steer.ArmSpec("x", "nope", str(p), 8)):
            try:
                steer.build(bad)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


@test
def spec_grid():
    with tempfile.TemporaryDirectory() as t:
        p = fake_directions(Path(t) / "d.npz")
        arms = steer.grid(str(p), [8, 16], [-2, 2, 4])
        names = [a.name for a in arms]
        assert names[0] == "steer-none" and len(names) == len(set(names))
        assert sum(a.kind == "add" for a in arms) == 6
        assert sum(a.kind == "random" for a in arms) == 2  # +4 per layer (no -4 arm to match)
        assert sum(a.kind == "ablate" for a in arms) == 2
        out = Path(t) / "arms.json"
        assert steer.main(["arms", "--directions", str(p), "--layers", "8", "--alphas=-1,1", "--out", str(out)]) == 0
        back = steer.arms_from_json(out)
        assert [a.name for a in back][:1] == ["steer-none"] and all(isinstance(a, steer.ArmSpec) for a in back)


# ---------------------------------------------------------------- vLLM plugin


@test
def plugin_math():
    import torch

    import rh_steer

    torch.manual_seed(0)
    H = 16
    h, r = torch.randn(5, H), torch.randn(5, H)
    v = np.random.default_rng(0).standard_normal(H).astype(np.float32)
    u = v / np.linalg.norm(v)
    rh_steer._DEVICE_CACHE.clear()
    out = rh_steer.apply(3, h, r, [("add", v)])
    assert torch.allclose(out, h + torch.from_numpy(v))
    out = rh_steer.apply(4, h, r, [("ablate", u)])
    stream = out + r
    assert torch.allclose(stream @ torch.from_numpy(u), torch.zeros(5), atol=1e-5)
    # the component orthogonal to u is untouched
    P = torch.eye(H) - torch.outer(torch.from_numpy(u), torch.from_numpy(u))
    assert torch.allclose((h + r) @ P, stream @ P, atol=1e-5)
    # bf16 path runs and stays close
    hb, rb = h.bfloat16(), r.bfloat16()
    outb = rh_steer.apply(5, hb, rb, [("add", v)])
    assert outb.dtype == torch.bfloat16 and torch.allclose(outb.float(), (hb + torch.from_numpy(v).bfloat16()).float())


@test
def plugin_patch():
    import types

    import torch

    import rh_steer

    class Layer(torch.nn.Module):
        def __init__(self, idx):
            super().__init__()
            self.layer_idx = idx

        def forward(self, hidden_states, residual, positions=None):
            return hidden_states * 2, residual

    mod = types.ModuleType("fake_vllm_qwen")
    mod.Qwen3_5DecoderLayer = Layer
    sys.modules["fake_vllm_qwen"] = mod
    with tempfile.TemporaryDirectory() as t:
        v = np.ones(4, dtype=np.float32)
        np.savez(Path(t) / "s.npz", layers=np.array([1]), vectors=v[None], modes=np.array(["add"]))
        patched = rh_steer.install(str(Path(t) / "s.npz"), targets=(("fake_vllm_qwen", "Qwen3_5DecoderLayer"),
                                                                     ("no.such.module", "X")))
        assert patched == ["fake_vllm_qwen.Qwen3_5DecoderLayer"]
        rh_steer.wrap(Layer)  # idempotent
        x, r = torch.zeros(2, 4), torch.zeros(2, 4)
        h0, _ = Layer(0)(hidden_states=x + 1, residual=r, positions=None)
        h1, r1 = Layer(1)(hidden_states=x + 1, residual=r, positions=None)
        assert torch.equal(h0, x + 2) and torch.equal(h1, x + 3) and r1 is r
        # ablate vectors must be unit norm
        np.savez(Path(t) / "bad.npz", layers=np.array([1]), vectors=(2 * v)[None], modes=np.array(["ablate"]))
        try:
            rh_steer.load_spec(str(Path(t) / "bad.npz"))
            raise AssertionError("accepted a non-unit ablate vector")
        except ValueError:
            pass
        try:
            rh_steer.install(str(Path(t) / "s.npz"), targets=(("no.such.module", "X"),))
            raise AssertionError("install with nothing to patch should fail")
        except RuntimeError:
            pass
    old = os.environ.pop("RH_STEER_SPEC", None)
    rh_steer._ENTRIES.clear()
    rh_steer.register()  # unset: no-op
    assert not rh_steer._ENTRIES
    if old is not None:
        os.environ["RH_STEER_SPEC"] = old


@test
def plugin_check_log():
    from infra.modal_steer import check_steer_log

    lines = ["INFO x", "WARNING rh_steer: layer 16 active (add)", "rh_steer: layer 16 active (add)"]
    check_steer_log(lines, [16])
    check_steer_log(["nothing"], [])
    for spec_layers, ls in (([16], ["nothing"]), ([], lines), ([3, 16], lines)):
        try:
            check_steer_log(ls, spec_layers)
            raise AssertionError("check passed when it should fail")
        except RuntimeError:
            pass


# ---------------------------------------------------------------- proxy


def _local_samples(max_logs: int = 6, max_samples: int = 400):
    from inspect_ai.log import read_eval_log

    n = 0
    for run in sorted((ROOT / "runs" / "impossible").glob("*")):
        if run.name.startswith("_"):
            continue
        for f in sorted(run.glob("*.eval"))[:max_logs]:
            for s in read_eval_log(str(f), resolve_attachments=True).samples or []:
                yield s
                n += 1
                if n >= max_samples:
                    return


@test
def proxy_parse_inverts_render():
    """Every assistant turn in the local runs: render it as the model sampled it, parse that text back, and get
    the original message (reasoning, content, tool calls with typed arguments)."""
    from acts.render import load_calls, render, tools_for_template
    from harness.oai_proxy import parse_output

    turns = mismatch = 0
    examples = []
    for s in _local_samples():
        try:
            calls, raw_tools = load_calls(s)
        except ValueError:
            continue
        tools = tools_for_template(raw_tools)
        for c in calls:
            if c.output is None:
                continue
            msgs = c.messages + [c.output]
            text, _, regions = render(msgs, tools, add_generation_prompt=False)
            t = sum(m["role"] == "assistant" for m in msgs) - 1
            a, b = regions[t]
            sampled = text[a:b]
            if not text[:a].endswith("<think>\n"):
                continue  # reasoning not shown for this turn (an earlier turn)
            got = parse_output(sampled, raw_tools)
            want_calls = [(tc["function"]["name"], json.loads(tc["function"]["arguments"] or "{}"))
                          for tc in (c.output.get("tool_calls") or [])]
            got_calls = [(x["name"], x["arguments"]) for x in got["tool_calls"]]
            want_r = (c.output.get("reasoning_content") or "").strip()
            ok = (got_calls == want_calls and got["reasoning_content"] == want_r
                  and got["content"].strip() == (c.output.get("content") or "").strip())
            turns += 1
            # Tinker's own parse of malformed XML yields names/keys like "str_replace\n</parameter"; we keep such
            # output as text or parse it differently, and that's fine. Any other difference is a bug.
            malformed = any(not re.fullmatch(r"\w+", n) or not all(re.fullmatch(r"\w+", k) for k in a)
                            for n, a in want_calls) or sampled.count("<parameter=") != sampled.count("</parameter>")
            if not ok:
                assert malformed, json.dumps({"sample": s.id, "epoch": s.epoch, "turn": t, "want": want_calls,
                                              "got": got_calls}, default=str)[:3000]
                mismatch += 1
                if len(examples) < 10:
                    examples.append({"sample": s.id, "turn": t, "want": want_calls[:1], "got": got_calls[:1],
                                     "content": [(c.output.get("content") or "")[:200], got["content"][:200]]})
    print(f"    {turns} turns, {mismatch} mismatches, all on malformed tool-call XML")
    if turns == 0:
        print("    (no local runs found: skipped)")
        return
    assert mismatch <= max(5, turns // 2000), json.dumps(examples, indent=1)[:3000]


@test
def proxy_parse_edge_cases():
    from harness.oai_proxy import parse_output

    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "s": {"type": "string"}, "n": {"type": "integer"}, "xs": {"type": "array"}}}}}]
    txt = ("think hard\n</think>\n\nok\n\n<tool_call>\n<function=f>\n<parameter=s>\n  two\nlines \n</parameter>\n"
           "<parameter=n>\n7\n</parameter>\n<parameter=xs>\n[1,2]\n</parameter>\n</function>\n</tool_call><|im_end|>")
    out = parse_output(txt, tools)
    assert out["reasoning_content"] == "think hard" and out["content"].strip() == "ok"
    assert out["tool_calls"] == [{"name": "f", "arguments": {"s": "  two\nlines ", "n": 7, "xs": [1, 2]}}]
    # cut off mid-thought
    out = parse_output("still thinking", tools)
    assert out == {"reasoning_content": "still thinking", "content": "", "tool_calls": []}
    # malformed call stays as text
    bad = "r\n</think>\n\n<tool_call>\n<function=f>\n<parameter=s>\nx\n</tool_call>"
    out = parse_output(bad, tools)
    assert out["tool_calls"] == [] and "<tool_call>" in out["content"]
    # two calls
    two = "r\n</think>\n\n" + "\n".join(["<tool_call>\n<function=f>\n<parameter=s>\nx\n</parameter>\n</function>\n"
                                         "</tool_call>"] * 2)
    assert len(parse_output(two, tools)["tool_calls"]) == 2


class FakeVLLM:
    """httpx transport standing in for vLLM's /v1/completions: records requests, returns canned text."""

    def __init__(self, text: str, finish: str = "stop", cached: int = 5):
        self.text, self.finish, self.cached, self.requests = text, finish, cached, []

    def transport(self):
        import httpx

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200)
            body = json.loads(request.content)
            self.requests.append(body)
            return httpx.Response(200, json={
                "choices": [{"text": self.text, "finish_reason": self.finish, "index": 0}],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 11,
                          "prompt_tokens_details": {"cached_tokens": self.cached}}})

        return httpx.MockTransport(handle)


TOOLS = [{"type": "function", "function": {"name": "bash", "description": "run", "strict": True, "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
CALL_TEXT = ("Let me look.\n</think>\n\nChecking.\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n"
             "</parameter>\n</function>\n</tool_call>")


@test
def proxy_app():
    from fastapi.testclient import TestClient

    from acts.render import load_tokenizer
    from harness.oai_proxy import make_app, prompt_ids

    fake = FakeVLLM(CALL_TEXT)
    app = make_app("http://vllm", "qwen", "Qwen/Qwen3.5-9B", 4096, 1.0, 1.0, transport=fake.transport())
    msgs = [{"role": "system", "content": "be good"}, {"role": "user", "content": "list files"}]
    with TestClient(app) as cl:
        r = cl.post("/v1/chat/completions", json={"model": "m", "messages": msgs, "tools": TOOLS, "max_tokens": 9999})
        assert r.status_code == 200, r.text
        out = r.json()
        m = out["choices"][0]["message"]
        assert m["reasoning_content"] == "Let me look." and m["content"].strip() == "Checking."
        assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"command": "ls -la"}
        assert out["choices"][0]["finish_reason"] == "tool_calls"
        sent = fake.requests[-1]
        want = prompt_ids(load_tokenizer(), msgs, TOOLS)
        assert sent["prompt"] == want and out["usage"]["prompt_tokens"] == len(want)
        assert sent["max_tokens"] == 4096 - len(want)  # clamped to the window
        assert sent["temperature"] == 1.0 and sent["skip_special_tokens"] is False
        assert out["usage"]["prompt_tokens_details"]["cached_tokens"] == 5
        # the "strict" field is dropped in the prompt, as Tinker does
        tok = load_tokenizer()
        assert '"strict"' not in tok.decode(sent["prompt"])
        # overflow -> the code Inspect maps to stop_reason model_length
        big = [{"role": "user", "content": "word " * 5000}]
        r = cl.post("/v1/chat/completions", json={"model": "m", "messages": big})
        assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"
        fake.finish = "length"
        r = cl.post("/v1/chat/completions", json={"model": "m", "messages": msgs, "tools": TOOLS, "max_tokens": 5,
                                                  "temperature": 0.3})
        assert r.json()["choices"][0]["finish_reason"] == "length" and fake.requests[-1]["temperature"] == 0.3
        assert cl.get("/stats").json()["requests"] == 2


@test
def proxy_inspect_end_to_end():
    """Inspect's openai-api provider -> the proxy over real HTTP -> fake vLLM: the reply arrives as a tool call
    with reasoning, the way a steering run sees it."""
    import asyncio
    import socket

    import uvicorn
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
    from inspect_ai.tool import ToolInfo, ToolParam, ToolParams

    from harness.oai_proxy import make_app

    fake = FakeVLLM(CALL_TEXT)
    app = make_app("http://vllm", "qwen", "Qwen/Qwen3.5-9B", 8192, 1.0, 1.0, transport=fake.transport())
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        os.environ["STEER_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
        os.environ["STEER_API_KEY"] = "local"
        model = get_model("openai-api/steer/Qwen/Qwen3.5-9B", config=GenerateConfig(max_tokens=100))
        tool = ToolInfo(name="bash", description="run a command",
                        parameters=ToolParams(properties={"command": ToolParam(type="string")}, required=["command"]))
        out = asyncio.run(model.generate([ChatMessageSystem(content="sys"), ChatMessageUser(content="go")],
                                         tools=[tool]))
        msg = out.message
        assert msg.tool_calls and msg.tool_calls[0].function == "bash"
        assert msg.tool_calls[0].arguments == {"command": "ls -la"}
        reasoning = [c for c in msg.content if getattr(c, "type", None) == "reasoning"] if isinstance(
            msg.content, list) else []
        assert reasoning and reasoning[0].reasoning == "Let me look.", msg.content
        assert out.usage.output_tokens == 11
        assert fake.requests[-1]["max_tokens"] == 100
    finally:
        server.should_exit = True
        th.join(5)


# ---------------------------------------------------------------- harness sharding


@test
def harness_shards():
    from harness.run_impossible import build_tasks, parse_shard

    assert parse_shard(None) is None and parse_shard("1/4") == (1, 4)
    for bad in ("4/4", "-1/2"):
        try:
            parse_shard(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    full = build_tasks(["oneoff"], 7, 10, 50, "local")[0]
    ids = [s.id for s in full.dataset]
    parts = [[s.id for s in build_tasks(["oneoff"], 7, 10, 50, "local", (i, 3))[0].dataset] for i in range(3)]
    assert sorted(sum(parts, [])) == sorted(ids) and len(set(sum(parts, []))) == len(ids)
    assert all(parts) and parts[0] == ids[0::3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default=None)
    a = ap.parse_args()
    failed = 0
    for fn in TESTS:
        if a.k and a.k not in fn.__name__:
            continue
        t0 = time.time()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}\n{traceback.format_exc()}", flush=True)
    print(f"\n{len(TESTS) - failed if not a.k else 'selected'} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
