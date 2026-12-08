"""Run any repo script on a Modal GPU: activation extraction, logprob parity, steering. The GPU counterpart of
infra/modal_job.py, with the same CLI plus a few flags in front of the script path:

    uv run modal run infra/modal_gpu.py --prefetch                       # base weights -> HF cache Volume (CPU, cheap)
    uv run modal run infra/modal_gpu.py --wait scripts/check_gpu.py      # short: wait, stream output
    uv run modal run --detach infra/modal_gpu.py scripts/<job>.py <args>  # long: keeps running after you disconnect
    uv run modal run infra/modal_gpu.py --gpu A100-80GB --timeout-h 2 --wait scripts/<job>.py <args>

Flags (before the script path): --gpu (default H100), --timeout-h (default 4; GPU time is the expensive part),
--wait (run in the foreground), --prefetch [repo [revision]]. Pull outputs with infra/modal_job.py --pull.

Without --wait the job is spawned and the command returns, so pass --detach then, or the app (and the job)
stops when the command exits.

Container:
- CUDA torch + the gpu dependency group, pinned from uv.lock (infra/modal_gpu_requirements.txt). Gated DeltaNet
  layers use flash-linear-attention's Triton kernels; causal-conv1d isn't installed (source-only, needs a CUDA
  build), so the short conv falls back to torch, which is cheap.
- Volumes: the runs Volume at /runs (as modal_job.py, committed every 30 s) and an HF cache Volume as HF_HOME,
  so each model downloads once. Download with --prefetch on a CPU container rather than on GPU time.
- Secrets: the one Tinker Secret (personal account, infra/config.py), plus your local HF token if there is one,
  attached to this run only (as infra/hf_publish_modal.py). The base model is public; a token is needed only
  for private fine-tuned repos.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if (_ROOT / "infra").is_dir():  # local run: make `infra` importable; in the container it's added below
    sys.path.insert(0, str(_ROOT))

import modal  # noqa: E402

from infra.config import (  # noqa: E402
    BASE_MODEL,
    HF_CACHE_MOUNT,
    HF_CACHE_VOLUME_NAME,
    MODAL_APP_PREFIX,
    MODAL_TINKER_SECRET,
    RUNS_MOUNT,
    RUNS_VOLUME_NAME,
    load_env,
)

REPO_MOUNT = "/root/repo"
DEFAULT_GPU = "H100"
DEFAULT_TIMEOUT_H = 4.0
RUNS_VOLUME = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)
HF_CACHE_VOLUME = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)


def _hf_secret() -> modal.Secret:
    """Local HF token as an ephemeral Secret (never stored in Modal). Empty if there is none."""
    if not modal.is_local():
        return modal.Secret.from_dict({})  # already attached at launch
    load_env()
    from huggingface_hub import get_token

    token = get_token()
    if not token:
        print("[modal_gpu] no HF token found: public models only", flush=True)
        return modal.Secret.from_dict({})
    return modal.Secret.from_dict({"HF_TOKEN": token})


SECRETS = [modal.Secret.from_name(MODAL_TINKER_SECRET), _hf_secret()]

image = (
    modal.Image.debian_slim(python_version="3.12")
    # git: pip installs impossiblebench/inspect_evals from git. gcc: Triton compiles a small launcher at runtime.
    .apt_install("git", "build-essential")
    .pip_install_from_requirements(str(_ROOT / "infra" / "modal_gpu_requirements.txt"), extra_options="--no-deps")
    .env(
        {
            "RH_RUNS_DIR": RUNS_MOUNT,
            "HF_HOME": HF_CACHE_MOUNT,
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("infra")
    .add_local_dir(
        str(_ROOT),
        REPO_MOUNT,
        ignore=[".git", ".claude", ".venv", ".env", "runs", "data", "**/__pycache__", "**/*.pyc"],
    )
)
app = modal.App(f"{MODAL_APP_PREFIX}-gpu", image=image)
VOLUMES = {RUNS_MOUNT: RUNS_VOLUME, HF_CACHE_MOUNT: HF_CACHE_VOLUME}


def _committer(stop: threading.Event, every_s: float = 30.0) -> None:
    while not stop.wait(every_s):
        try:
            RUNS_VOLUME.commit()
        except Exception as e:
            print(f"[modal_gpu] volume commit failed: {type(e).__name__}: {e}", flush=True)


def _reload(vol: modal.Volume) -> None:
    try:
        vol.reload()
    except RuntimeError as e:  # a retry in the same container still has files open
        print(f"[modal_gpu] volume reload skipped ({e})", flush=True)


@app.function(
    secrets=SECRETS,
    gpu=DEFAULT_GPU,
    cpu=8.0,
    memory=64 * 1024,  # host RAM: loading 19 GB of bf16 shards plus headroom
    timeout=int(DEFAULT_TIMEOUT_H * 3600),
    volumes=VOLUMES,
)
def run_script(script: str, args: list[str]) -> None:
    import runpy

    os.chdir(REPO_MOUNT)
    sys.path.insert(0, REPO_MOUNT)
    _reload(RUNS_VOLUME)
    _reload(HF_CACHE_VOLUME)
    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    try:
        sys.argv = [script, *args]
        runpy.run_path(script, run_name="__main__")
    finally:
        stop.set()
        RUNS_VOLUME.commit()
        HF_CACHE_VOLUME.commit()  # keep anything downloaded mid-job (e.g. a fine-tuned checkpoint)


@app.function(secrets=SECRETS, cpu=4.0, memory=8 * 1024, timeout=2 * 3600, volumes=VOLUMES)
def prefetch(repo: str, revision: str | None = None) -> str:
    """Download a model repo into the HF cache Volume on a CPU container, so GPU jobs don't pay for it."""
    from huggingface_hub import snapshot_download

    _reload(HF_CACHE_VOLUME)
    path = snapshot_download(repo, revision=revision)
    HF_CACHE_VOLUME.commit()
    n_bytes = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    return f"{repo}@{revision or 'main'} -> {path} ({n_bytes / 1e9:.1f} GB)"


def _pop_flag(argv: list[str], flag: str) -> str | None:
    if flag in argv[:4]:  # flags go before the script path
        i = argv.index(flag)
        if i + 1 >= len(argv):
            sys.exit(f"{flag} needs a value")
        value = argv[i + 1]
        del argv[i : i + 2]
        return value
    return None


@app.local_entrypoint()
def main(*argv: str) -> None:
    argv = list(argv)
    if argv[:1] == ["--"]:  # tolerate a leading separator
        argv = argv[1:]
    if argv[:1] == ["--prefetch"]:
        repo = argv[1] if len(argv) > 1 else BASE_MODEL
        print(prefetch.remote(repo, argv[2] if len(argv) > 2 else None))
        return
    gpu = _pop_flag(argv, "--gpu") or DEFAULT_GPU
    timeout_h = float(_pop_flag(argv, "--timeout-h") or DEFAULT_TIMEOUT_H)
    wait = argv[:1] == ["--wait"]
    if wait:
        argv = argv[1:]
    if not argv or not argv[0].endswith(".py"):
        sys.exit(
            "usage: modal run [--detach] infra/modal_gpu.py [--gpu H100] [--timeout-h 4] [--wait] "
            "<script.py> [script args...]\n       modal run infra/modal_gpu.py --prefetch [repo [revision]]"
        )
    script, args = argv[0], argv[1:]
    if not (_ROOT / script).is_file():
        sys.exit(f"no such script in the repo: {script}")
    fn = run_script.with_options(gpu=gpu, timeout=int(timeout_h * 3600))
    if wait:  # short jobs: run in the foreground and stream the output here
        fn.remote(script, args)
        return
    call = fn.spawn(script, args)
    print(
        f"started {script} on Modal ({gpu}, timeout {timeout_h:g} h, Tinker secret: {MODAL_TINKER_SECRET})\n"
        f"  app id:  {app.app_id}\n  call id: {call.object_id}\n"
        f"  logs:    modal app logs {app.app_id}\n"
        f"  pull:    uv run modal run infra/modal_job.py --pull <path under runs/>",
        flush=True,
    )
