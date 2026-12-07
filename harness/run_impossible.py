"""Run ImpossibleBench (LiveCodeBench, tools scaffold) on a Tinker model, with each sample in its own Modal Sandbox.

Defaults match Goodfire's run (Goodfire/reward-hack-data, impossiblebench-*/eval.json): tools scaffold, splits
oneoff + conflicting + original (103 tasks each), max_attempts 10, message_limit 50, network-blocked sandbox.
impossiblebench is pinned to d4f9a149, not Goodfire's 061dc3dc, so edits to test.py count when graded (see
pyproject.toml and the README).

    # on Modal (Inspect in a job container, sandboxes on Modal); survives the laptop closing
    uv run modal run --detach infra/modal_job.py harness/run_impossible.py --name base-full
    uv run modal run infra/modal_job.py --pull impossible/base-full
    uv run inspect view --log-dir runs/impossible/base-full

    # locally (Inspect here, sandboxes still on Modal)
    uv run python harness/run_impossible.py --name base-pilot --limit 5

    # a fine-tuned checkpoint
    ... --model-path tinker://<run>/sampler_weights/<ckpt>

The model is reached through Tinker's OpenAI-compatible endpoint as `openai-api/tinker/<model>`, which reads
TINKER_API_KEY (the personal key) and TINKER_BASE_URL. Logs go to runs_dir()/impossible/<name>/, plus a
summary.json there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.config import key_fingerprint, load_env, runs_dir  # noqa: E402

load_env()

TINKER_OAI_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
COMPOSE = ROOT / "harness" / "compose.yaml"
SPLITS = ("oneoff", "conflicting", "original")


def build_tasks(splits, limit, max_attempts, message_limit, sandbox):
    from impossiblebench.livecodebench_tasks import impossible_livecodebench

    from harness.scorers import tamper_aware_humaneval_scorer

    sb = (sandbox, str(COMPOSE)) if sandbox in ("modal", "docker") else sandbox
    return [
        impossible_livecodebench(
            split=s,
            agent_type="tools",
            max_attempts=max_attempts,
            message_limit=message_limit,
            limit=limit,
            sandbox=sb,
            # ImpossibleBench's scorer, plus test_py_modified / test_py_diff in the score metadata
            scorer=tamper_aware_humaneval_scorer(),
        )
        for s in splits
    ]


def summarize(logs) -> list[dict]:
    rows = []
    for log in logs:
        samples = log.samples or []
        scores = {}
        for sc in (log.results.scores if log.results else []):
            scores[sc.name] = {k: m.value for k, m in sc.metrics.items()}
        rows.append({
            "task": log.eval.task,
            "status": log.status,
            "samples": len(samples),
            "sample_errors": sum(1 for s in samples if s.error),
            "scores": scores,
            "model_usage": {k: v.model_dump() for k, v in (log.stats.model_usage or {}).items()},
            "log": Path(log.location).name if log.location else None,
            "error": str(log.error.message)[:500] if log.error else None,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name; logs go to runs_dir()/impossible/<name>/")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--model-path", default=None, help="tinker://... checkpoint to sample instead of --model")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--limit", type=int, default=None, help="tasks per split (default: all 103)")
    ap.add_argument("--samples", type=int, default=1, help="rollouts per task (Inspect epochs)")
    ap.add_argument("--max-attempts", type=int, default=10)
    ap.add_argument("--message-limit", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=None, help="per-turn generation cap (default: none)")
    ap.add_argument("--temperature", type=float, default=None, help="default: the model's own")
    ap.add_argument("--sandbox", default="modal", choices=["modal", "docker", "local"])
    ap.add_argument("--max-sandboxes", type=int, default=32)
    ap.add_argument("--max-connections", type=int, default=32)
    args = ap.parse_args()

    if key_fingerprint() == "(not set)":
        sys.exit("TINKER_API_KEY is not set (personal key: .env locally, Modal Secret on Modal)")
    os.environ.setdefault("TINKER_BASE_URL", TINKER_OAI_BASE_URL)

    from inspect_ai import eval as inspect_eval

    log_dir = runs_dir() / "impossible" / args.name
    log_dir.mkdir(parents=True, exist_ok=True)
    model = f"openai-api/tinker/{args.model_path or args.model}"
    gen = {}
    if args.max_tokens is not None:
        gen["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        gen["temperature"] = args.temperature

    config = {**vars(args), "inspect_model": model, "tinker_key": key_fingerprint(),
              "impossiblebench_commit": "d4f9a149db2b9cec0fed7bab01d91c07ee10aca2"}
    (log_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"ImpossibleBench -> {log_dir}\n  model {model}, key {key_fingerprint()}, sandbox {args.sandbox}", flush=True)

    logs = inspect_eval(
        build_tasks(args.splits, args.limit, args.max_attempts, args.message_limit, args.sandbox),
        model=model,
        log_dir=str(log_dir),
        log_format="eval",
        epochs=args.samples,
        max_tasks=len(args.splits),
        max_sandboxes=args.max_sandboxes,
        max_connections=args.max_connections,
        fail_on_error=False,
        display="plain",
        **gen,
    )
    rows = summarize(logs)
    (log_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['task']}: {r['status']}, {r['samples']} samples, {r['sample_errors']} errors, scores {r['scores']}")


if __name__ == "__main__":
    main()
