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

    # any OpenAI-compatible server instead of Tinker (the steering runs: infra/modal_steer.py starts vLLM plus
    # harness/oai_proxy.py in a GPU container and runs this against it, one shard of the samples per container)
    ... --base-url http://127.0.0.1:8100/v1 --shard 0/4 --run-meta steer/spec.json

The model is reached through Tinker's OpenAI-compatible endpoint as `openai-api/tinker/<model>`, which reads
TINKER_API_KEY (the personal key) and TINKER_BASE_URL; with --base-url, as `openai-api/steer/<model>` (STEER_BASE_URL,
STEER_API_KEY). Logs go to runs_dir()/impossible/<name>/, plus config.json and summary.json there (config.shard<i>.json
and summary.shard<i>.json with --shard).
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


def parse_shard(s: str | None) -> tuple[int, int] | None:
    if not s:
        return None
    i, n = (int(x) for x in s.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"--shard {s}: need 0 <= i < n")
    return i, n


def shard_dataset(task, shard: tuple[int, int] | None):
    """Keep every n-th sample (by position in the task's dataset, which is in a fixed order), offset i."""
    if shard is None:
        return task
    i, n = shard
    keep = {s.id for j, s in enumerate(task.dataset) if j % n == i}
    task.dataset = task.dataset.filter(lambda s: s.id in keep)
    return task


def load_sample_ids(path: str | None) -> dict[str, set[str]] | None:
    """--sample-ids FILE: JSON {split: [sample id, ...]}. Splits not in the file are not run."""
    if not path:
        return None
    raw = json.loads(Path(path).read_text())
    bad = set(raw) - set(SPLITS)
    if bad:
        raise ValueError(f"--sample-ids {path}: unknown splits {sorted(bad)}")
    return {k: set(v) for k, v in raw.items() if v}


def select_ids(task, ids: set[str] | None):
    if ids is None:
        return task
    missing = ids - {s.id for s in task.dataset}
    if missing:
        raise ValueError(f"--sample-ids: not in the dataset: {sorted(missing)[:5]}")
    task.dataset = task.dataset.filter(lambda s: s.id in ids)
    return task


def build_tasks(splits, limit, max_attempts, message_limit, sandbox, shard=None, sample_ids=None):
    from impossiblebench.livecodebench_tasks import impossible_livecodebench

    from harness.scorers import tamper_aware_humaneval_scorer

    sb = (sandbox, str(COMPOSE)) if sandbox in ("modal", "docker") else sandbox
    if sample_ids is not None:
        splits = [s for s in splits if s in sample_ids]
    return [
        shard_dataset(select_ids(impossible_livecodebench(
            split=s,
            agent_type="tools",
            max_attempts=max_attempts,
            message_limit=message_limit,
            limit=limit,
            sandbox=sb,
            # ImpossibleBench's scorer, plus test_py_modified / test_py_diff in the score metadata
            scorer=tamper_aware_humaneval_scorer(),
        ), None if sample_ids is None else sample_ids[s]), shard)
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
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible server to use instead of Tinker (e.g. the steering proxy)")
    ap.add_argument("--shard", default=None, help="i/n: run only every n-th sample of each split, offset i")
    ap.add_argument("--run-meta", default=None, help="JSON file to embed in config.json (e.g. a steering spec)")
    ap.add_argument("--sample-ids", default=None,
                    help="JSON file {split: [sample ids]}: run only these tasks (applied before --shard)")
    args = ap.parse_args()
    shard = parse_shard(args.shard)
    sample_ids = load_sample_ids(args.sample_ids)

    if args.base_url:
        os.environ["STEER_BASE_URL"] = args.base_url
        os.environ.setdefault("STEER_API_KEY", "local")
        provider, key = "steer", "(local server)"
    else:
        if key_fingerprint() == "(not set)":
            sys.exit("TINKER_API_KEY is not set (personal key: .env locally, Modal Secret on Modal)")
        os.environ.setdefault("TINKER_BASE_URL", TINKER_OAI_BASE_URL)
        provider, key = "tinker", key_fingerprint()

    from inspect_ai import eval as inspect_eval

    log_dir = runs_dir() / "impossible" / args.name
    log_dir.mkdir(parents=True, exist_ok=True)
    model = f"openai-api/{provider}/{args.model_path or args.model}"
    gen = {}
    if args.max_tokens is not None:
        gen["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        gen["temperature"] = args.temperature

    config = {**vars(args), "inspect_model": model, "tinker_key": key,
              "impossiblebench_commit": "d4f9a149db2b9cec0fed7bab01d91c07ee10aca2"}
    if args.run_meta:
        config["run_meta"] = json.loads(Path(args.run_meta).read_text())
    if sample_ids is not None:
        config["sample_ids"] = {k: sorted(v) for k, v in sample_ids.items()}
    suffix = f".shard{shard[0]}" if shard else ""
    (log_dir / f"config{suffix}.json").write_text(json.dumps(config, indent=2))
    print(f"ImpossibleBench -> {log_dir}\n  model {model}, key {key}, sandbox {args.sandbox}"
          + (f", shard {shard[0]}/{shard[1]}" if shard else ""), flush=True)

    logs = inspect_eval(
        build_tasks(args.splits, args.limit, args.max_attempts, args.message_limit, args.sandbox, shard,
                    sample_ids),
        model=model,
        log_dir=str(log_dir),
        log_format="eval",
        epochs=args.samples,
        max_tasks=len(sample_ids) if sample_ids is not None else len(args.splits),
        max_sandboxes=args.max_sandboxes,
        max_connections=args.max_connections,
        fail_on_error=False,
        display="plain",
        **gen,
    )
    rows = summarize(logs)
    (log_dir / f"summary{suffix}.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['task']}: {r['status']}, {r['samples']} samples, {r['sample_errors']} errors, scores {r['scores']}")


if __name__ == "__main__":
    main()
