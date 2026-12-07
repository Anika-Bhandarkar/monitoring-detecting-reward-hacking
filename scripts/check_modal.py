"""Modal smoke test for this repo's job infrastructure (replaces vals-hacks' check_modal.py, which tested the C++
grader). Run it before launching real jobs:

    uv run python scripts/check_modal.py                  # foreground + detached job, ~2-4 min
    uv run python scripts/check_modal.py --skip-detached  # foreground job only, ~1 min

It launches scripts/check_modal_probe.py through infra/modal_job.py exactly as a real job would, then checks:
  1. the container builds and imports tinker;
  2. the job sees the personal Tinker key (same last-4 as your local .env, when that's set) and no other
     credential-like env vars, i.e. only the one Modal Secret is attached;
  3. .env was not shipped into the image;
  4. outputs written under runs_dir() reach the runs Volume and come back with --pull;
  5. a --detach job keeps running after the launching command exits.
Cleans up its own files on the Volume and in ./runs afterwards. Costs well under $0.01.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.config import MODAL_TINKER_SECRET, key_fingerprint, load_env  # noqa: E402

load_env()

PROBE = "scripts/check_modal_probe.py"
RESULTS: list[tuple[bool, str]] = []


def check(ok: bool, what: str) -> bool:
    RESULTS.append((ok, what))
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    return ok


def modal_run(*args: str, timeout: int = 900) -> subprocess.CompletedProcess:
    cmd = ["uv", "run", "modal", "run", *args]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def pull_report(token: str, mode: str) -> dict | None:
    r = modal_run("infra/modal_job.py", "--pull", f"_checks/{token}", timeout=300)
    path = ROOT / "runs" / "_checks" / token / f"{mode}.json"
    if r.returncode != 0 or not path.exists():
        return None
    return json.loads(path.read_text())


def check_report(rep: dict, mode: str, local_fp: str) -> None:
    fp = rep["tinker_key_fingerprint"]
    check(fp != "(not set)", f"{mode}: job has TINKER_API_KEY from secret '{MODAL_TINKER_SECRET}' ({fp})")
    if local_fp != "(not set)":
        check(fp == local_fp, f"{mode}: job key matches local .env key ({fp} vs {local_fp})")
    check(rep["credential_env_names"] == ["TINKER_API_KEY"],
          f"{mode}: only TINKER_API_KEY is present, no other credentials ({rep['credential_env_names']})")
    check(not rep["dotenv_in_image"], f"{mode}: .env was not shipped into the image")
    check(rep["runs_dir"] == "/runs", f"{mode}: runs_dir() is the Modal Volume ({rep['runs_dir']})")
    check(rep.get("tinker_ok", False), f"{mode}: Tinker reachable from Modal {rep.get('tinker_error', '')}".rstrip())
    check(rep.get("tinker_has_qwen35_9b", False), f"{mode}: Qwen/Qwen3.5-9B is available on Tinker")


def cleanup(token: str) -> None:
    shutil.rmtree(ROOT / "runs" / "_checks" / token, ignore_errors=True)
    try:
        from infra.modal_job import RUNS_VOLUME

        RUNS_VOLUME.remove_file(f"_checks/{token}", recursive=True)
    except Exception as e:
        print(f"(cleanup on the Volume failed, harmless: {type(e).__name__}: {e})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-detached", action="store_true")
    ap.add_argument("--detached-timeout", type=int, default=300, help="seconds to wait for the detached job")
    args = ap.parse_args()

    local_fp = key_fingerprint()
    print(f"local TINKER_API_KEY: {local_fp}" + ("  (no .env key: skipping the local-vs-Modal key match)"
                                                 if local_fp == "(not set)" else ""))
    token = uuid.uuid4().hex[:10]
    try:
        # 1. foreground job (--wait): the command blocks until the job finishes.
        r = modal_run("infra/modal_job.py", "--wait", PROBE, token, "foreground")
        if not check(r.returncode == 0, "foreground job (--wait) ran and exited cleanly"):
            print((r.stdout + r.stderr)[-3000:])
        else:
            rep = pull_report(token, "foreground")
            if check(rep is not None, "foreground: output written on Modal came back with --pull"):
                check_report(rep, "foreground", local_fp)

        # 2. detached job: the launching command returns at once; the job must finish on its own.
        if not args.skip_detached:
            r = modal_run("--detach", "infra/modal_job.py", PROBE, token, "detached")
            if not check(r.returncode == 0 and "call id" in r.stdout, "detached job launched"):
                print((r.stdout + r.stderr)[-3000:])
            else:
                deadline, rep = time.time() + args.detached_timeout, None
                while time.time() < deadline and rep is None:
                    time.sleep(20)
                    rep = pull_report(token, "detached")
                if check(rep is not None, "detached: job finished after the launcher exited, output pulled"):
                    check_report(rep, "detached", local_fp)
    finally:
        cleanup(token)

    failed = [w for ok, w in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("Modal infra NOT ready:\n  - " + "\n  - ".join(failed))
    else:
        print("Modal infra OK")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
