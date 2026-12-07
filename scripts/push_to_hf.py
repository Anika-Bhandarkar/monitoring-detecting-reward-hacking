"""Export a Tinker checkpoint and upload it to the Hugging Face Hub (private by default).

    # PEFT adapter of one checkpoint, as a branch of the run's repo (what activation extraction loads)
    uv run python scripts/push_to_hf.py --tinker-path tinker://<run>/weights/step-0040 \
        --repo-id <hf-user>/qwen35-9b-sorh-sft --revision step-0040

    # the chosen final checkpoint on main, merged into full weights (~18 GB; needs ~20 GB free disk)
    uv run python scripts/push_to_hf.py --tinker-path tinker://<run>/weights/final \
        --repo-id <hf-user>/qwen35-9b-sorh-sft-merged --format merged

    # export only, no upload: check the files first
    uv run python scripts/push_to_hf.py --tinker-path tinker://<run>/weights/final --export-only --workdir runs/hf/final

    # upload a folder you already have (e.g. an earlier --export-only)
    uv run python scripts/push_to_hf.py --local-dir runs/hf/final/peft --repo-id <hf-user>/qwen35-9b-sorh-sft

    # on a GPU box (RunPod/Modal), no Tinker needed: activation caches / probe vectors as a dataset repo
    python scripts/push_to_hf.py --local-dir acts/run1 --repo-id <hf-user>/rh-activations --repo-type dataset

Only --tinker-path needs Tinker (to download the adapter). --local-dir needs just huggingface_hub.

Large merged builds can run on Modal instead: infra/hf_publish_modal.py takes the same flags.

Needs TINKER_API_KEY (personal) and HF_TOKEN (a write token from huggingface.co/settings/tokens) in .env,
or a cached `uv run hf auth login`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.config import key_fingerprint, load_env  # noqa: E402
from infra.hf_publish import DEFAULT_BASE_MODEL, FORMATS, ExportSpec, export_checkpoint, publish_checkpoint, upload_folder  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tinker-path", help="tinker://<run>/{sampler_weights,weights,external_weights}/<name>")
    src.add_argument("--local-dir", type=Path, help="upload this folder as-is instead of exporting")
    ap.add_argument("--repo-id", help="<hf-user-or-org>/<name>; required unless --export-only")
    ap.add_argument("--revision", help="branch to upload to (e.g. step-0040); default main")
    ap.add_argument("--repo-type", choices=("model", "dataset"), default="model",
                    help="with --local-dir: 'dataset' for activations, probe vectors, labels")
    ap.add_argument("--format", dest="fmt", choices=FORMATS, default="adapter")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--public", action="store_true", help="make a NEW repo public (existing repos keep their setting)")
    ap.add_argument("--workdir", type=Path, help="keep exported files here (default: temp dir, deleted after)")
    ap.add_argument("--export-only", action="store_true", help="download + build, don't upload")
    return ap


def run(args: argparse.Namespace) -> str:
    load_env()
    if not args.export_only and not args.repo_id:
        raise SystemExit("--repo-id is required unless --export-only")

    if args.local_dir:
        url = upload_folder(args.local_dir, args.repo_id, revision=args.revision, private=not args.public,
                            base_model=args.base_model, repo_type=args.repo_type)
        print(f"uploaded {args.local_dir} -> {url}")
        return url

    print(f"Tinker key {key_fingerprint()} | {args.tinker_path} -> {args.fmt}", flush=True)
    spec = ExportSpec(tinker_path=args.tinker_path, base_model=args.base_model, fmt=args.fmt)
    if args.export_only:
        workdir = args.workdir or ROOT / "runs" / "hf" / args.tinker_path.rstrip("/").split("/")[-1]
        folder = export_checkpoint(spec, workdir)
        print(f"exported -> {folder}")
        return str(folder)

    url = publish_checkpoint(spec, args.repo_id, revision=args.revision, private=not args.public,
                             workdir=args.workdir, keep=args.workdir is not None)
    print(f"uploaded -> {url}")
    return url


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
