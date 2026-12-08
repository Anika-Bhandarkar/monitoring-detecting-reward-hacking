"""Run any repo script on Modal (CPU container), billed to the personal Tinker account, so long jobs survive the
laptop closing. Adapted from vals-hacks' eval_agentic_modal.py, generalized to any script and reduced to one
Tinker account: the container gets only the Modal Secret named in infra/config.py.

    uv run modal run infra/modal_job.py --wait scripts/check_tinker.py --list-only   # short: wait, stream output
    uv run modal run --detach infra/modal_job.py scripts/<job>.py <its args...>       # long: keeps running
    uv run modal run infra/modal_job.py --pull <path under runs/>                     # Volume -> ./runs/<path>

Without --wait the job is spawned and the command returns, so always pass --detach then (otherwise the app
stops, and the job with it, when the command exits).

Everything after the script path is passed to the script untouched. Inside the container the repo is at
/root/repo (cwd) and `infra.config.runs_dir()` points at the runs Volume, which is committed every 30 s, so
scripts that write under runs_dir() can resume and be pulled while they run.

After changing dependencies, regenerate the container's pinned requirements (see infra/modal_requirements.txt).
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
    MODAL_APP_PREFIX,
    MODAL_TINKER_SECRET,
    RUNS_MOUNT,
    RUNS_VOLUME_NAME,
)

TORCH_VERSION = "2.15.0"  # keep equal to uv.lock; installed from the CPU wheel index
REPO_MOUNT = "/root/repo"
RUNS_VOLUME = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(f"torch=={TORCH_VERSION}", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install_from_requirements(str(_ROOT / "infra" / "modal_requirements.txt"), extra_options="--no-deps")
    .env({"RH_RUNS_DIR": RUNS_MOUNT, "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("infra")
    .add_local_dir(
        str(_ROOT),
        REPO_MOUNT,
        ignore=[".git", ".claude", ".venv", ".env", "runs", "data", "**/__pycache__", "**/*.pyc"],
    )
)
app = modal.App(f"{MODAL_APP_PREFIX}-job", image=image)


def _committer(stop: threading.Event, every_s: float = 30.0) -> None:
    while not stop.wait(every_s):
        try:
            RUNS_VOLUME.commit()
        except Exception as e:
            print(f"[modal_job] volume commit failed: {type(e).__name__}: {e}", flush=True)


@app.function(
    secrets=[modal.Secret.from_name(MODAL_TINKER_SECRET)],
    cpu=2.0,
    memory=4096,
    timeout=24 * 3600,
    volumes={RUNS_MOUNT: RUNS_VOLUME},
)
def run_script(script: str, args: list[str]) -> None:
    import runpy

    os.chdir(REPO_MOUNT)
    sys.path.insert(0, REPO_MOUNT)
    try:
        RUNS_VOLUME.reload()
    except RuntimeError as e:  # a retry in the same container still has files open
        print(f"[modal_job] volume reload skipped ({e})", flush=True)
    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    try:
        sys.argv = [script, *args]
        runpy.run_path(script, run_name="__main__")
    finally:
        stop.set()
        RUNS_VOLUME.commit()


def pull(rel: str) -> None:
    rel = rel.strip("/")
    dest, n = _ROOT / "runs" / rel, 0
    for entry in RUNS_VOLUME.iterdir(rel, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        out = _ROOT / "runs" / entry.path
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            for chunk in RUNS_VOLUME.read_file(entry.path):
                f.write(chunk)
        n += 1
    print(f"pulled {n} files -> {dest}")


@app.local_entrypoint()
def main(*argv: str) -> None:
    argv = list(argv)
    if argv[:1] == ["--"]:  # tolerate a leading separator
        argv = argv[1:]
    if argv[:1] == ["--pull"]:
        if len(argv) != 2:
            sys.exit("usage: modal run infra/modal_job.py --pull <path under runs/>")
        pull(argv[1])
        return
    wait = argv[:1] == ["--wait"]
    if wait:
        argv = argv[1:]
    if not argv or not argv[0].endswith(".py"):
        sys.exit("usage: modal run [--detach] infra/modal_job.py [--wait] <script.py> [script args...]")
    script, args = argv[0], argv[1:]
    if not (_ROOT / script).is_file():
        sys.exit(f"no such script in the repo: {script}")
    if wait:  # short jobs: run in the foreground and stream the output here
        run_script.remote(script, args)
        return
    call = run_script.spawn(script, args)
    print(
        f"started {script} on Modal (Tinker secret: {MODAL_TINKER_SECRET})\n"
        f"  app id:  {app.app_id}\n  call id: {call.object_id}\n"
        f"  logs:    modal app logs {app.app_id}\n"
        f"  pull:    uv run modal run infra/modal_job.py --pull <path under runs/>",
        flush=True,
    )
