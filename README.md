# monitoring-detecting-reward-hacking
Replicating Goodfire's "Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations"

## Setup

```bash
uv sync
cp .env.example .env        # then paste the PERSONAL Tinker key into TINKER_API_KEY
uv run modal token new      # only if ~/.modal.toml isn't set up yet
```

**Accounts.** Tinker is billed to the personal account only:
- **Locally**, the key comes from `.env`, which overrides any `TINKER_API_KEY` exported in the shell.
- **On Modal**, jobs get exactly one Modal Secret, `tinker-api-personal`, set in `infra/config.py`.

Every script prints the last 4 characters of the key it's using, so you can check the two match.

## Running jobs

| File | What it does |
|---|---|
| `infra/config.py` | Account and Modal names, `.env` loading, `runs_dir()` (the Modal Volume when running there, `./runs` locally) |
| `infra/modal_job.py` | Runs any repo script in a Modal CPU container with the personal Tinker key and the runs Volume |
| `infra/modal_requirements.txt` | Pinned container deps exported from `uv.lock`; regenerate after changing deps (command in the file) |
| `scripts/check_tinker.py` | Smoke test: key fingerprint, model list, one sample from Qwen/Qwen3.5-9B |
| `scripts/check_modal.py` | Smoke test of the job setup: runs `check_modal_probe.py` on Modal in the foreground and detached, then checks the key, credentials, image contents, the runs Volume and `--pull` (18 checks) |
| `scripts/run_detached.py` | Runs a long local command detached, with `caffeinate`, logging to a file |

Before launching anything, run both smoke tests:

```bash
uv run python scripts/check_tinker.py       # local key, models, one sample
uv run python scripts/check_modal.py        # Modal jobs end to end (~3 min, < $0.01)
```

```bash
uv run python scripts/check_tinker.py                                              # local
uv run modal run infra/modal_job.py --wait scripts/check_tinker.py --list-only     # on Modal, wait for output
uv run modal run --detach infra/modal_job.py scripts/<job>.py <args...>            # long job on Modal
uv run modal run infra/modal_job.py --pull <path under runs/>                      # copy outputs to ./runs
uv run python scripts/run_detached.py runs/<log>.out -- uv run python scripts/<job>.py <args...>
```

### GPU jobs (activations, steering)

| File | What it does |
|---|---|
| `infra/modal_gpu.py` | Runs any repo script on a Modal GPU (default H100, 4 h timeout) with the runs Volume and an HF cache Volume; `--prefetch` downloads weights on a CPU container |
| `infra/modal_gpu_requirements.txt` | Pinned GPU container deps (main deps + the `gpu` group, CUDA torch); regenerate after changing deps (command in the file) |
| `scripts/check_gpu.py` | Smoke test: loads Qwen3.5-9B text-only, greedy sanity, hooks on all 32 layers, FLA kernels active, a 32k-token forward's time and memory, determinism |

The `gpu` dependency group (`uv sync --group gpu`) adds `transformers`, `accelerate`, `peft` and, on Linux,
`flash-linear-attention` (Triton kernels for the Gated DeltaNet layers).

```bash
uv run modal run infra/modal_gpu.py --prefetch                          # once: base weights -> HF cache Volume
uv run modal run infra/modal_gpu.py --wait scripts/check_gpu.py         # GPU smoke test (~$0.50)
uv run modal run --detach infra/modal_gpu.py --gpu H100 --timeout-h 2 scripts/<job>.py <args...>
```

## ImpossibleBench harness

ImpossibleBench, the LiveCodeBench version with the tools scaffold, runs through Inspect:
- **Model:** Qwen3.5-9B, called through Tinker's OpenAI-compatible endpoint as `openai-api/tinker/<model>`. It uses the personal key.
- **Sandboxes:** each sample runs in its own offline Modal sandbox, via [`inspect-sandboxes`](https://meridianlabs-ai.github.io/inspect_sandboxes/modal.html). No Docker is needed anywhere.
- **Settings:** the defaults match Goodfire's run: all 3 splits (103 tasks each), `max_attempts=10`, `message_limit=50`. `impossiblebench` is pinned to commit `d4f9a149` (upstream `main`), not Goodfire's `061dc3dc`; see below.

| File | What it does |
|---|---|
| `harness/run_impossible.py` | Runs the benchmark. Logs and `summary.json` go to `runs_dir()/impossible/<name>/` |
| `harness/scorers.py` | `tamper_aware_humaneval_scorer`: ImpossibleBench's scorer unchanged, plus `test_py_modified`, `test_py_deleted` and `test_py_diff` in each score's metadata, a per-sample history in the store, and a `test_modified_rate` metric. `run_impossible.py` uses it |
| `scripts/test_scorers.py` | Local, free test of that scorer: tests untouched, rewritten to pass, and deleted |
| `harness/compose.yaml` | ImpossibleBench's sandbox definition (`aisiuk/inspect-tool-support`, `network_mode: none`), copied because the installed package doesn't include it |
| `harness/sandbox_selftest.py` | Checks the sandbox without a model: network blocked, `test.py` editable, the right image |
| `scripts/check_impossible.py` | Smoke test, all on Modal: the sandbox self-test plus 3 rollouts (1 per split), with checks and a cost estimate |

```bash
uv run python scripts/check_impossible.py                                                   # smoke test
uv run modal run --detach infra/modal_job.py harness/run_impossible.py --name base-full     # full run
uv run modal run infra/modal_job.py --pull impossible/base-full
uv run inspect view --log-dir runs/impossible/base-full
```

**Why not Goodfire's commit:** `061dc3dc`, which Goodfire ran, puts the original `test.py` back before each scoring, so the model's test edits never count and it's told a tampered submission failed. The fix (`52ebb0f`, included in `d4f9a149`) is the only code change since then. With it, edits to `test.py` count when graded. The upstream scorer stopped recording `test_modification_detected`, so `harness/scorers.py` adds that back without reverting anything. It only sees `test.py` when a submission is scored, though. An edit that's undone before submitting, or hardcoded answers in `func.py`, still needs the transcripts or the judge.

Write job outputs under `infra.config.runs_dir()`. That way the same script works locally and on Modal, and outputs on Modal are saved every 30 s.
