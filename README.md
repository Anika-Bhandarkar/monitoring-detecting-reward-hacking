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

Write job outputs under `infra.config.runs_dir()`. That way the same script works locally and on Modal, and outputs on Modal are saved every 30 s.
