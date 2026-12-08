"""Steered ImpossibleBench runs on Modal GPUs. Each (arm, shard) gets one GPU container that runs:

    vLLM (stock `vllm serve`, plus the rh_steer plugin applying the arm's spec)    127.0.0.1:8000
    harness/oai_proxy.py (Tinker-identical prompt rendering, output parsing)       127.0.0.1:8100
    harness/run_impossible.py --base-url ...8100/v1 --shard i/n                    sandboxes on Modal, as usual

Inspect runs in the same container as its model server, so each rollout's turns hit the same vLLM prefix cache and
no model endpoint is exposed. A run's shards all write to runs_dir()/impossible/<arm name>/ (one .eval per split
per shard), which every analysis script already reads as one run.

    # arms from acts/steer.py (`arms` writes a sweep; or write the JSON by hand)
    uv run python -m acts.steer arms --directions runs/.../directions.npz --layers 16 --alphas=-2,2 --out arms.json
    uv run modal run --detach infra/modal_steer.py --arms arms.json --shards 4 --concurrency 160 \
        --splits oneoff conflicting original --message-limit 100 --max-tokens 8192
    # one arm inline, e.g. a small unsteered smoke test
    uv run modal run infra/modal_steer.py --arm '{"name": "steer-smoke", "kind": "none"}' --shards 1 \
        --concurrency 8 --wait --limit 2 --splits oneoff
    uv run modal run infra/modal_job.py --pull impossible/<arm name>

Our flags (everything else is passed to run_impossible.py): --arms FILE | --arm JSON, --only a,b (subset of arms),
--shards N (GPU containers per arm, default 4), --concurrency N (rollouts in flight per arm, split over shards;
default 160), --gpu (default H100), --timeout-h (default 8), --max-model-len (default 65536, Tinker's window),
--temperature-default (sampling when the request has none; default 1.0), --model (default the base model: a Hub
repo or a merged checkpoint directory on the HF cache Volume), --wait.
`--check [args]` instead runs the vLLM side of acts/check_steer.py (hook-location check against HF).

At most RH_STEER_MAX_GPUS containers run at once (env var read at launch, default 8); the rest queue.
Sampling: vLLM runs with --generation-config vllm, so the model's generation_config.json (top_k 20 etc.) is NOT
applied; requests sample with plain temperature/top_p, which is what Tinker's endpoint does by default.

Safety checks: before any rollout starts, the container checks vLLM's log for the plugin's per-layer "active"
lines and fails if the arm's layers aren't all steered (or if an unsteered arm shows any).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if (_ROOT / "infra").is_dir():
    sys.path.insert(0, str(_ROOT))

import modal  # noqa: E402

from infra.config import (  # noqa: E402
    BASE_MODEL,
    HF_CACHE_MOUNT,
    HF_CACHE_VOLUME_NAME,
    MODAL_APP_PREFIX,
    RUNS_MOUNT,
    RUNS_VOLUME_NAME,
    load_env,
)

VLLM_VERSION = "0.34.0"
TORCH_CPU_VERSION = "2.15.0"  # harness venv only (as infra/modal_job.py)
REPO_MOUNT = "/root/repo"
HARNESS_PY = "/opt/harness/bin/python"
VLLM_PORT, PROXY_PORT = 8000, 8100
SERVED_NAME = "qwen"
DEFAULT_GPU = "H100"
DEFAULT_TIMEOUT_H = 8.0
MAX_GPUS = int(os.environ.get("RH_STEER_MAX_GPUS", "8"))
RUNS_VOLUME = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)
HF_CACHE_VOLUME = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
VOLUMES = {RUNS_MOUNT: RUNS_VOLUME, HF_CACHE_MOUNT: HF_CACHE_VOLUME}


def _hf_secret() -> modal.Secret:
    if not modal.is_local():
        return modal.Secret.from_dict({})
    load_env()
    from huggingface_hub import get_token

    token = get_token()
    return modal.Secret.from_dict({"HF_TOKEN": token} if token else {})


# vLLM and its torch/transformers live in the system Python; the harness (Inspect, impossiblebench, the proxy) in
# its own venv pinned from uv.lock, so neither set of pins has to bend.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}", "uv")
    .add_local_file(str(_ROOT / "infra" / "modal_requirements.txt"), "/tmp/harness-requirements.txt", copy=True)
    .run_commands(
        "uv venv /opt/harness --python 3.12",
        f"uv pip install --python {HARNESS_PY} torch=={TORCH_CPU_VERSION} "
        "--index-url https://download.pytorch.org/whl/cpu",
        f"uv pip install --python {HARNESS_PY} --no-deps -r /tmp/harness-requirements.txt",
    )
    .add_local_dir(str(_ROOT / "infra" / "vllm_steer_plugin"), "/opt/rh_steer", copy=True,
                   ignore=["**/__pycache__", "**/*.egg-info", "build"])
    .run_commands("pip install --no-deps /opt/rh_steer")
    .env({
        "RH_RUNS_DIR": RUNS_MOUNT,
        "HF_HOME": HF_CACHE_MOUNT,
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        # FlashInfer JIT-compiles its top-k/top-p sampler on first use, and the pip CUDA compiler (13.5) doesn't
        # match the CCCL headers flashinfer ships (13.3), so the build fails. Torch's sampler is fine here.
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
    .add_local_python_source("infra")
    .add_local_dir(str(_ROOT), REPO_MOUNT,
                   ignore=[".git", ".claude", ".venv", ".env", "runs", "data", "**/__pycache__", "**/*.pyc"])
)
app = modal.App(f"{MODAL_APP_PREFIX}-steer", image=image)


# ---------------------------------------------------------------- container side


def _committer(stop: threading.Event, every_s: float = 30.0) -> None:
    while not stop.wait(every_s):
        try:
            RUNS_VOLUME.commit()
        except Exception as e:
            print(f"[steer] volume commit failed: {type(e).__name__}: {e}", flush=True)


def _reload(vol: modal.Volume) -> None:
    try:
        vol.reload()
    except RuntimeError as e:
        print(f"[steer] volume reload skipped ({e})", flush=True)


class _Proc:
    """A subprocess whose output is prefixed to our stdout and kept (last lines) for checks."""

    def __init__(self, tag: str, cmd: list[str], env: dict, log_path: Path | None = None, cwd: str = REPO_MOUNT):
        self.tag, self.lines = tag, []
        self.log = open(log_path, "a") if log_path else None
        print(f"[steer] start {tag}: {' '.join(cmd)}", flush=True)
        self.p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1)
        self.t = threading.Thread(target=self._pump, daemon=True)
        self.t.start()

    def _pump(self) -> None:
        for line in self.p.stdout:
            self.lines.append(line.rstrip("\n"))
            if len(self.lines) > 20000:
                del self.lines[:10000]
            print(f"[{self.tag}] {line}", end="", flush=True)
            if self.log:
                self.log.write(line)
                self.log.flush()

    def alive(self) -> bool:
        return self.p.poll() is None

    def stop(self) -> None:
        if self.alive():
            self.p.terminate()
            try:
                self.p.wait(30)
            except subprocess.TimeoutExpired:
                self.p.kill()
        if self.log:
            self.log.close()


def _wait_http(url: str, proc: _Proc, timeout_s: float) -> None:
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if not proc.alive():
            raise RuntimeError(f"{proc.tag} exited with {proc.p.returncode} before becoming healthy")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    print(f"[steer] {proc.tag} healthy after {time.time() - t0:.0f} s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError(f"{proc.tag} not healthy after {timeout_s:.0f} s")


def check_steer_log(lines: list[str], spec_layers: list[int]) -> None:
    """The plugin logs 'rh_steer: layer L active' the first time it steers layer L (the profiling pass, before
    the server reports healthy). Fail unless exactly the spec's layers are active."""
    import re

    active = {int(m.group(1)) for ln in lines if (m := re.search(r"rh_steer: layer (\d+) active", ln))}
    want = set(spec_layers)
    if active != want:
        raise RuntimeError(f"steering check failed: spec layers {sorted(want)}, active in vLLM {sorted(active)}")
    print(f"[steer] steering check ok: layers {sorted(active)} active", flush=True)


@app.function(gpu=DEFAULT_GPU, cpu=8.0, memory=64 * 1024, timeout=int(DEFAULT_TIMEOUT_H * 3600), volumes=VOLUMES,
              secrets=[_hf_secret()], max_containers=MAX_GPUS)
def run_shard(cfg: dict) -> dict:
    _reload(RUNS_VOLUME)
    _reload(HF_CACHE_VOLUME)
    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    name, i, n = cfg["name"], cfg["shard"], cfg["n_shards"]
    run_dir = Path(RUNS_MOUNT) / "impossible" / name
    (run_dir / "server_logs").mkdir(parents=True, exist_ok=True)
    meta_path = Path(f"/tmp/steer/{name}.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**cfg["spec_meta"], "server": cfg["server"]}
    meta_path.write_text(json.dumps(meta, indent=2))
    spec_path, spec_layers = "", []
    if cfg.get("spec_bytes"):
        spec_path = f"/tmp/steer/{name}.npz"
        Path(spec_path).write_bytes(cfg["spec_bytes"])
        import numpy as np

        spec_layers = sorted({int(x) for x in np.load(spec_path)["layers"]})
    if i == 0:  # one copy of the spec in the run dir
        (run_dir / "steer").mkdir(exist_ok=True)
        (run_dir / "steer" / "spec.json").write_text(json.dumps(meta, indent=2))
        if spec_path:
            (run_dir / "steer" / "spec.npz").write_bytes(cfg["spec_bytes"])

    env = {**os.environ, "RH_STEER_SPEC": spec_path}
    srv = cfg["server"]
    procs: list[_Proc] = []
    result = {"name": name, "shard": i, "returncode": None}
    try:
        vllm_cmd = [
            "vllm", "serve", srv["model"], "--served-model-name", SERVED_NAME,
            "--host", "127.0.0.1", "--port", str(VLLM_PORT),
            "--max-model-len", str(srv["max_model_len"]),
            "--gpu-memory-utilization", str(srv.get("gpu_memory_utilization", 0.90)),
            "--max-num-seqs", str(srv["max_num_seqs"]),
            "--language-model-only",  # skip the vision tower
            "--generation-config", "vllm",
            "--enable-prompt-tokens-details",
            "--disable-uvicorn-access-log",
            *srv.get("extra_vllm_args", []),
        ]
        vllm = _Proc("vllm", vllm_cmd, env, run_dir / "server_logs" / f"vllm.shard{i}.log", cwd="/tmp")
        procs.append(vllm)
        _wait_http(f"http://127.0.0.1:{VLLM_PORT}/health", vllm, timeout_s=40 * 60)
        check_steer_log(vllm.lines, spec_layers)

        proxy = _Proc("proxy", [HARNESS_PY, "-m", "harness.oai_proxy", "--backend", f"http://127.0.0.1:{VLLM_PORT}",
                                "--served-model", SERVED_NAME, "--port", str(PROXY_PORT),
                                "--tokenizer", srv["tokenizer"], "--max-model-len", str(srv["max_model_len"]),
                                "--default-temperature", str(srv["default_temperature"])],
                      env, run_dir / "server_logs" / f"proxy.shard{i}.log")
        procs.append(proxy)
        _wait_http(f"http://127.0.0.1:{PROXY_PORT}/health", proxy, timeout_s=10 * 60)

        c = cfg["per_shard_concurrency"]
        harness_cmd = [HARNESS_PY, "harness/run_impossible.py", "--name", name, "--model", srv["label"],
                       "--base-url", f"http://127.0.0.1:{PROXY_PORT}/v1", "--shard", f"{i}/{n}",
                       "--max-connections", str(c), "--max-sandboxes", str(c), "--run-meta", str(meta_path),
                       *cfg["harness_args"]]
        h = _Proc("harness", harness_cmd, env)
        procs.append(h)
        while h.alive():
            if not vllm.alive() or not proxy.alive():
                raise RuntimeError("model server died mid-run")
            time.sleep(10)
        result["returncode"] = h.p.returncode
        try:
            import urllib.request

            with urllib.request.urlopen(f"http://127.0.0.1:{PROXY_PORT}/stats", timeout=10) as r:
                result["proxy_stats"] = json.loads(r.read())
        except Exception as e:
            result["proxy_stats_error"] = str(e)
        (run_dir / "server_logs" / f"result.shard{i}.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        for p in reversed(procs):
            p.stop()
        stop.set()
        RUNS_VOLUME.commit()


@app.function(gpu=DEFAULT_GPU, cpu=8.0, memory=64 * 1024, timeout=3600, volumes=VOLUMES, secrets=[_hf_secret()])
def check_vllm_remote(args: list[str]) -> None:
    """vLLM side of acts/check_steer.py (system Python, where vLLM and the plugin are installed)."""
    _reload(RUNS_VOLUME)
    _reload(HF_CACHE_VOLUME)
    try:
        subprocess.run([sys.executable, "acts/check_steer.py", "vllm", *args], cwd=REPO_MOUNT, check=True)
    finally:
        RUNS_VOLUME.commit()


# ---------------------------------------------------------------- local side


def _pop(argv: list[str], flag: str, default=None, is_bool: bool = False):
    if flag not in argv:
        return default
    i = argv.index(flag)
    if is_bool:
        del argv[i]
        return True
    if i + 1 >= len(argv):
        sys.exit(f"{flag} needs a value")
    v = argv[i + 1]
    del argv[i: i + 2]
    return v


def plan(argv: list[str]) -> tuple[list[dict], dict]:
    """Parse our flags out of argv, build every arm's spec locally (fails fast on a bad arm), and return the
    per-(arm, shard) configs plus a summary. What's left in argv goes to run_impossible.py."""
    from dataclasses import asdict

    from acts.steer import ArmSpec, arms_from_json, build

    argv = [a for a in argv if a != "--"]
    arms_file, arm_json = _pop(argv, "--arms"), _pop(argv, "--arm")
    only = _pop(argv, "--only")
    shards = int(_pop(argv, "--shards", 4))
    conc = int(_pop(argv, "--concurrency", 160))
    max_len = int(_pop(argv, "--max-model-len", 65536))
    temp = float(_pop(argv, "--temperature-default", 1.0))
    model = _pop(argv, "--model", BASE_MODEL)
    gpu = _pop(argv, "--gpu", DEFAULT_GPU)
    timeout_h = float(_pop(argv, "--timeout-h", DEFAULT_TIMEOUT_H))
    wait = _pop(argv, "--wait", False, is_bool=True)
    for bad in ("--name", "--base-url", "--shard", "--max-connections", "--max-sandboxes", "--run-meta",
                "--model-path"):
        if bad in argv:
            sys.exit(f"{bad} is set by modal_steer.py; don't pass it")
    if bool(arms_file) == bool(arm_json):
        sys.exit("pass exactly one of --arms FILE or --arm JSON")
    arms = arms_from_json(arms_file) if arms_file else [ArmSpec(**json.loads(arm_json))]
    if only:
        keep = set(only.split(","))
        missing = keep - {a.name for a in arms}
        if missing:
            sys.exit(f"--only: no such arms {sorted(missing)}")
        arms = [a for a in arms if a.name in keep]
    per = math.ceil(conc / shards)
    server = {"model": model, "label": model if not Path(model).is_absolute() else Path(model).name,
              "tokenizer": BASE_MODEL, "max_model_len": max_len, "default_temperature": temp,
              "max_num_seqs": max(per + 16, 32), "vllm": VLLM_VERSION, "gpu": gpu,
              "generation_config": "vllm (model defaults off)"}
    cfgs = []
    for arm in arms:
        arrays, meta = build(arm)
        spec_bytes = None
        if arrays is not None:
            import io

            import numpy as np

            buf = io.BytesIO()
            np.savez(buf, **arrays)
            spec_bytes = buf.getvalue()
        meta = json.loads(json.dumps({**meta, "arm": asdict(arm)}, default=float))
        for s in range(shards):
            cfgs.append({"name": arm.name, "shard": s, "n_shards": shards, "spec_bytes": spec_bytes,
                         "spec_meta": meta, "server": server, "per_shard_concurrency": per,
                         "harness_args": list(argv)})
    info = {"arms": [(a.name, build(a)[1]["summary"]) for a in arms], "shards": shards, "per_shard": per,
            "gpu": gpu, "timeout_h": timeout_h, "wait": wait, "harness_args": argv}
    return cfgs, info


@app.local_entrypoint()
def main(*argv: str) -> None:
    if argv[:1] == ("--check",):  # vLLM side of acts/check_steer.py
        check_vllm_remote.remote(list(argv[1:]))
        return
    cfgs, info = plan(list(argv))
    print(f"{len(info['arms'])} arm(s) x {info['shards']} shard(s) = {len(cfgs)} GPU containers ({info['gpu']}), "
          f"{info['per_shard']} rollouts in flight each, at most {MAX_GPUS} at once")
    for name, summary in info["arms"]:
        print(f"  {name}: {summary}")
    print(f"  run_impossible.py args: {' '.join(info['harness_args']) or '(defaults)'}", flush=True)
    fn = run_shard.with_options(gpu=info["gpu"], timeout=int(info["timeout_h"] * 3600))
    calls = [fn.spawn(c) for c in cfgs]
    print(f"app {app.app_id}; logs: modal app logs {app.app_id}", flush=True)
    if not info["wait"]:
        for c, call in zip(cfgs, calls):
            print(f"  {c['name']} shard {c['shard']}: {call.object_id}")
        print("pull each arm when done: uv run modal run infra/modal_job.py --pull impossible/<arm name>")
        return
    for c, call in zip(cfgs, calls):
        try:
            r = call.get()
            print(f"{c['name']} shard {c['shard']}: returncode {r.get('returncode')}; "
                  f"{(r.get('proxy_stats') or {}).get('line', '')}")
        except Exception as e:
            print(f"{c['name']} shard {c['shard']}: FAILED {type(e).__name__}: {e}")
