"""Hugging Face Hub smoke test for the upload path (infra/hf_publish.py). Run it before publishing real checkpoints:

    uv run python scripts/check_hf.py                                   # token, upload, round-trip; ~30 s
    uv run python scripts/check_hf.py --tinker-path tinker://<run>/sampler_weights/<name>   # + real adapter export
    uv run modal run infra/hf_publish_modal.py --smoke                  # same check inside a Modal container

Checks:
  1. a Hugging Face token is found (HF_TOKEN in .env, or a cached `hf auth login`) and has write access;
  2. upload_folder creates a PRIVATE model repo and a private dataset repo (for activations / probe vectors);
  3. files land on a per-run branch and download back byte-for-byte;
  4. with --tinker-path: the checkpoint downloads from Tinker, converts to a PEFT adapter, uploads, and its
     adapter_config.json downloads back.

Uses two scratch repos, <you>/rh-monitoring-smoke-test and <you>/rh-monitoring-smoke-test-data. Each run writes to
its own branch and deletes that branch afterwards; the (private, near-empty) repos are kept for the next run
unless you pass --delete-repos. Free apart from a negligible Tinker download with --tinker-path.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.config import key_fingerprint, load_env  # noqa: E402
from infra.hf_publish import DEFAULT_BASE_MODEL, ExportSpec, export_checkpoint, upload_folder  # noqa: E402

SCRATCH_NAME = "rh-monitoring-smoke-test"
RESULTS: list[tuple[bool, str]] = []


def check(ok: bool, what: str) -> bool:
    RESULTS.append((ok, what))
    print(f"[{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    return ok


def check_token(api) -> str | None:
    """Returns the username, or None if there's no usable token."""
    import os

    from huggingface_hub import get_token

    token = get_token()
    source = "HF_TOKEN" if os.environ.get("HF_TOKEN") else "cached `hf auth login`"
    if not check(token is not None, f"Hugging Face token found ({source}, {key_fingerprint('HF_TOKEN') if os.environ.get('HF_TOKEN') else 'cached'})"):
        print("       add HF_TOKEN=<write token from huggingface.co/settings/tokens> to .env, or run `uv run hf auth login`")
        return None
    try:
        info = api.whoami()
    except Exception as e:
        check(False, f"token is valid (whoami failed: {type(e).__name__}: {e})")
        return None
    user = info["name"]
    role = info.get("auth", {}).get("accessToken", {}).get("role", "?")
    check(True, f"token is valid: user {user!r}")
    if role == "read":
        check(False, "token has write access (it's a read-only token; make a write or fine-grained one)")
        return None
    note = "" if role == "write" else f" (role {role!r}: write access is confirmed by the upload below)"
    check(True, f"token role allows uploads{note}")
    return user


def round_trip(api, repo_id: str, repo_type: str, branch: str) -> None:
    """Upload a nonce file with upload_folder (the real code path) to `branch`, then download and compare."""
    from huggingface_hub import hf_hub_download

    nonce = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
        folder = Path(src)
        (folder / "payload.json").write_text(json.dumps({"nonce": nonce}) + "\n")
        try:
            url = upload_folder(folder, repo_id, revision=branch, private=True, repo_type=repo_type,
                                commit_message="smoke test")
        except Exception as e:
            check(False, f"upload to {repo_type} repo {repo_id}@{branch} ({type(e).__name__}: {e})")
            return
        check(True, f"uploaded to {repo_type} repo: {url}")

        private = api.repo_info(repo_id, repo_type=repo_type).private
        check(private is True, f"{repo_type} repo is private")

        got = hf_hub_download(repo_id, "payload.json", repo_type=repo_type, revision=branch, local_dir=dst)
        check(json.loads(Path(got).read_text()).get("nonce") == nonce, f"{repo_type} file downloads back unchanged")


def tinker_export(api, repo_id: str, branch: str, tinker_path: str, base_model: str) -> None:
    from huggingface_hub import hf_hub_download

    print(f"\nTinker key {key_fingerprint()} | exporting {tinker_path} as a PEFT adapter...", flush=True)
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as dst:
        try:
            folder = export_checkpoint(ExportSpec(tinker_path=tinker_path, base_model=base_model), Path(work))
        except Exception as e:
            check(False, f"export from Tinker ({type(e).__name__}: {e})")
            return
        files = sorted(p.name for p in folder.iterdir())
        check("adapter_config.json" in files and any(f.endswith(".safetensors") for f in files),
              f"exported PEFT adapter: {', '.join(files)}")
        try:
            upload_folder(folder, repo_id, revision=branch, private=True, base_model=base_model,
                          commit_message=f"smoke test: adapter from {tinker_path}")
            got = hf_hub_download(repo_id, "adapter_config.json", revision=branch, local_dir=dst)
        except Exception as e:
            check(False, f"adapter upload/download ({type(e).__name__}: {e})")
            return
        same = json.loads(Path(got).read_text()) == json.loads((folder / "adapter_config.json").read_text())
        check(same, "adapter uploads and its adapter_config.json downloads back unchanged")


def cleanup(api, repos: list[tuple[str, str]], branch: str, delete_repos: bool) -> None:
    for repo_id, repo_type in repos:
        try:
            if delete_repos:
                assert repo_id.split("/")[-1].startswith(SCRATCH_NAME), repo_id  # never delete anything else
                api.delete_repo(repo_id, repo_type=repo_type, missing_ok=True)
                print(f"deleted scratch repo {repo_type}:{repo_id}")
            else:
                api.delete_branch(repo_id, branch=branch, repo_type=repo_type)
        except Exception as e:
            print(f"cleanup of {repo_type}:{repo_id}@{branch} failed ({type(e).__name__}: {e}); delete it by hand")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tinker-path", help="also export this checkpoint as a PEFT adapter and upload it")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--namespace", help="user or org for the scratch repos (default: the token's user)")
    ap.add_argument("--delete-repos", action="store_true", help="delete the scratch repos afterwards")
    args = ap.parse_args(argv)

    load_env()
    from huggingface_hub import HfApi

    api = HfApi()
    user = check_token(api)
    if user is not None:
        ns = args.namespace or user
        model_repo, data_repo = f"{ns}/{SCRATCH_NAME}", f"{ns}/{SCRATCH_NAME}-data"
        branch = f"smoke-{uuid.uuid4().hex[:8]}"
        print(f"\nscratch repos: {model_repo}, {data_repo} (branch {branch})", flush=True)
        try:
            round_trip(api, model_repo, "model", branch)
            round_trip(api, data_repo, "dataset", branch)
            if args.tinker_path:
                tinker_export(api, model_repo, branch, args.tinker_path, args.base_model)
        finally:
            cleanup(api, [(model_repo, "model"), (data_repo, "dataset")], branch, args.delete_repos)

    failed = [w for ok, w in RESULTS if not ok]
    print("\nHugging Face upload OK" if not failed else f"\n{len(failed)} check(s) failed (see above)")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
