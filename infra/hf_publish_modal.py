"""Run scripts/push_to_hf.py on Modal: for merged builds (~18 GB) or uploads that should survive the laptop
closing. Same flags as push_to_hf.py.

    uv run modal run --detach infra/hf_publish_modal.py --tinker-path tinker://<run>/weights/final \
        --repo-id <hf-user>/qwen35-9b-sorh-sft-merged --format merged

    uv run modal run infra/hf_publish_modal.py --smoke     # scripts/check_hf.py, run inside the container

Secrets:
- Tinker: the one stored Modal Secret, `tinker-api-personal` (infra/config.py). No other Tinker key is used.
- Hugging Face: NOT a stored Modal Secret. Your local HF_TOKEN (from .env or `hf auth login`) is attached
  to this run only, via an ephemeral Secret built at launch.

Exports are written under /runs/hf/ on the runs Volume and deleted after upload unless --workdir is given.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.config import MODAL_APP_PREFIX, MODAL_TINKER_SECRET, RUNS_MOUNT, RUNS_VOLUME_NAME, load_env  # noqa: E402


def _hf_secret() -> modal.Secret:
    if not modal.is_local():
        return modal.Secret.from_dict({})  # already attached at launch
    load_env()
    from huggingface_hub import get_token

    token = get_token()
    if not token:
        raise SystemExit("No Hugging Face token: add HF_TOKEN to .env or run `uv run hf auth login`.")
    return modal.Secret.from_dict({"HF_TOKEN": token})


RUNS_VOLUME = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    # same versions as uv.lock
    .pip_install("tinker==0.42.0", "tinker-cookbook==0.8.0", "transformers==5.27.0", "huggingface-hub==2.6.0",
                 "safetensors==0.8.0", "python-dotenv==1.2.4")
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_python_source("infra", "scripts")
)
app = modal.App(f"{MODAL_APP_PREFIX}-hf-publish", image=image)


@app.function(
    secrets=[modal.Secret.from_name(MODAL_TINKER_SECRET), _hf_secret()],
    volumes={RUNS_MOUNT: RUNS_VOLUME},
    cpu=4.0,
    memory=40 * 1024,      # merged 9B in bf16 is ~18 GB; "auto" merge streams shards, this leaves headroom
    timeout=4 * 3600,
)
def publish(argv: list[str]) -> str:
    from scripts import push_to_hf

    args = push_to_hf.build_parser().parse_args(argv)
    if args.workdir is None:
        # big exports go to the Volume, not the container's small disk; deleted after upload
        name = (args.tinker_path or "local").rstrip("/").split("/")[-1]
        args.workdir, keep = Path(RUNS_MOUNT) / "hf" / f"{name}-{args.fmt}", False
    else:
        args.workdir, keep = Path(RUNS_MOUNT) / args.workdir, True
    try:
        url = push_to_hf.run(args)
    finally:
        if not keep:
            import shutil

            shutil.rmtree(args.workdir, ignore_errors=True)
        RUNS_VOLUME.commit()
    return url


@app.function(secrets=[modal.Secret.from_name(MODAL_TINKER_SECRET), _hf_secret()], cpu=1.0, memory=8 * 1024,
              timeout=30 * 60)
def smoke(argv: list[str]) -> int:
    """scripts/check_hf.py inside the container: proves the launch-time HF token and the Tinker secret reach it."""
    from scripts import check_hf

    return check_hf.main(argv)


@app.local_entrypoint()
def main(*argv: str) -> None:
    if argv and argv[0] == "--smoke":   # uv run modal run infra/hf_publish_modal.py --smoke [check_hf.py flags]
        if smoke.remote(list(argv[1:])) != 0:
            raise SystemExit(1)
        return
    print(publish.remote(list(argv)))
