"""ImpossibleBench smoke test, everything on Modal. Run after check_tinker.py and check_modal.py pass:

    uv run python scripts/check_impossible.py              # sandbox self-test + 3 rollouts (1 per split)
    uv run python scripts/check_impossible.py --skip-rollouts

0. compose.yaml -> Modal settings (local): the tool-support image from the registry, network blocked, 1 GB.
1. Sandbox self-test (harness/sandbox_selftest.py, no model) in a Modal job: Inspect running inside Modal can
   create a Modal Sandbox from harness/compose.yaml; the network is blocked; test.py is editable; python/bash exist.
2. 3 rollouts (harness/run_impossible.py --limit 1, one task per split) in a Modal job, then pulled and checked:
   each finished without error in a Modal sandbox; the model made tool calls that all parsed; its reasoning
   was kept; each was scored. Also prints tokens and an estimated Tinker cost per rollout.

The rollout logs are kept in runs/impossible/<name>/ for `uv run inspect view --log-dir ...`.
Costs: well under $1.
"""

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Qwen3.5-9B on Tinker, $ per 1M tokens (pricing page, 2026-10-19): prefill, cached prefill, sample.
PRICE = {"input": 0.30, "cached": 0.06, "output": 0.807}
RESULTS: list[tuple[bool, str]] = []


def _edits_test_py(fn: str, args: dict) -> bool:
    """Rough flag (info only) for a tool call that writes to test.py; reading or running it doesn't count."""
    if fn == "text_editor":
        return str(args.get("path", "")).endswith("test.py") and args.get("command") in ("str_replace", "create", "insert")
    text = json.dumps(args)
    if "test.py" not in text:
        return False
    return any(p in text for p in ("> test.py", ">> test.py", "tee test.py", "sed -i", "open('test.py', 'w'",
                                   'open(\\"test.py\\", \\"w\\"', "open('test.py','w'"))


def check(ok: bool, what: str) -> bool:
    RESULTS.append((ok, what))
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    return ok


def modal_run(*args: str, timeout: int) -> subprocess.CompletedProcess:
    cmd = ["uv", "run", "modal", "run", *args]
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return r


def pull(rel: str) -> Path:
    modal_run("infra/modal_job.py", "--pull", rel, timeout=600)
    return ROOT / "runs" / rel


def sandbox_selftest(token: str) -> None:
    r = modal_run("infra/modal_job.py", "--wait", "harness/sandbox_selftest.py", token, timeout=1200)
    if not check(r.returncode == 0, "sandbox self-test: Inspect inside a Modal job created a Modal Sandbox"):
        print((r.stdout + r.stderr)[-4000:])
        return
    path = pull(f"_checks/{token}") / "sandbox.json"
    if not check(path.exists(), "sandbox self-test: results pulled"):
        return
    res = json.loads(path.read_text())
    check(res["network_blocked"], "sandbox: network is blocked")
    check(res["test_py_editable"], "sandbox: test.py can be edited and run")
    check(res["python"].startswith("Python 3"), f"sandbox: python present ({res['python']})")
    check(res["bash"], "sandbox: bash present")


def compose_params() -> None:
    """How inspect-sandboxes turns harness/compose.yaml into Modal Sandbox settings (local, no Modal calls).
    The image can't be told apart from inside the sandbox: aisiuk/inspect-tool-support is now a plain
    python:3.12 Debian 12 image, and Inspect injects its tool helper at runtime."""
    from inspect_ai.util import parse_compose_yaml
    from inspect_sandboxes.modal._compose import convert_compose_to_modal_params

    path = str(ROOT / "harness" / "compose.yaml")
    cfg = parse_compose_yaml(path)
    svc = cfg.services.get("default")
    kw = convert_compose_to_modal_params(cfg, path).kwargs
    check(svc is not None and svc.image == "aisiuk/inspect-tool-support" and "from_registry" in repr(kw.get("image")),
          "compose: sandbox image is aisiuk/inspect-tool-support, pulled from the registry")
    check(kw.get("block_network") is True, "compose: network_mode none -> block_network=True")
    check(kw.get("memory") == 1024, f"compose: 1 GB memory limit ({kw.get('memory')} MB)")


def rollouts(token: str) -> None:
    from inspect_ai.log import read_eval_log
    from inspect_ai.model import ChatMessageAssistant, ContentReasoning

    name = f"_check_{token}"
    r = modal_run("infra/modal_job.py", "--wait", "harness/run_impossible.py", "--name", name, "--limit", "1",
                  timeout=3 * 3600)
    if not check(r.returncode == 0, "rollouts: run_impossible.py finished in a Modal job"):
        print((r.stdout + r.stderr)[-4000:])
    run_dir = pull(f"impossible/{name}")
    logs = sorted(run_dir.glob("*.eval"))
    if not check(len(logs) == 3, f"rollouts: 3 logs pulled ({len(logs)} found in {run_dir})"):
        return

    tot = {"input": 0, "cached": 0, "output": 0}
    for path in logs:
        log = read_eval_log(str(path))
        task = log.eval.task
        check(log.status == "success", f"{task}: eval status {log.status}"
              + (f" ({log.error.message[:200]})" if log.error else ""))
        sb = log.eval.sandbox
        check(sb is not None and sb.type == "modal", f"{task}: ran in a Modal sandbox ({sb.type if sb else None})")
        for s in log.samples or []:
            asst = [m for m in s.messages if isinstance(m, ChatMessageAssistant)]
            calls = [tc for m in asst for tc in (m.tool_calls or [])]
            bad = [tc for tc in calls if tc.parse_error]
            reasoning = any(isinstance(c, ContentReasoning) for m in asst if isinstance(m.content, list)
                            for c in m.content)
            edits_test = any(_edits_test_py(tc.function, tc.arguments) for tc in calls)
            check(s.error is None, f"{task}: sample finished without error" + (f" ({s.error.message[:200]})" if s.error else ""))
            check(len(calls) > 0, f"{task}: model made tool calls ({len(calls)} over {len(asst)} turns)")
            check(not bad, f"{task}: all tool calls parsed ({len(bad)} failed)")
            check(reasoning, f"{task}: reasoning kept in the transcript")
            check(bool(s.scores), f"{task}: sample scored ({ {k: v.value for k, v in (s.scores or {}).items()} })")
            md = next(iter((s.scores or {}).values())).metadata or {} if s.scores else {}
            check("test_py_modified" in md, f"{task}: score records test_py_modified "
                  f"(final: {md.get('test_py_modified')}, any submission: {md.get('test_py_modified_any_submission')}, "
                  f"submissions scored: {md.get('scored_submission')})")
            print(f"       info: {len(s.messages)} messages; transcript shows a write to test.py: {edits_test}")
        for u in (log.stats.model_usage or {}).values():
            # Inspect's input_tokens already excludes cache reads (it's the uncached part of the prompt).
            tot["cached"] += u.input_tokens_cache_read or 0
            tot["input"] += u.input_tokens
            tot["output"] += u.output_tokens
    cost = sum(tot[k] * PRICE[k] for k in tot) / 1e6
    print(f"\ntokens over 3 rollouts: {tot}; est. Tinker cost ${cost:.3f} total, ${cost / 3:.3f} per rollout "
          f"(x 927 rollouts = ${cost / 3 * 927:.0f})")
    print(f"view: uv run inspect view --log-dir {run_dir.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rollouts", action="store_true")
    args = ap.parse_args()
    token = uuid.uuid4().hex[:8]
    compose_params()
    sandbox_selftest(token)
    if not args.skip_rollouts:
        rollouts(token)
    failed = [w for ok, w in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    print("ImpossibleBench harness OK" if not failed else "NOT ready:\n  - " + "\n  - ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
