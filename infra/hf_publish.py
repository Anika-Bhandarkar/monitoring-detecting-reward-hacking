"""Export Tinker checkpoints and upload them to the Hugging Face Hub.

Thin wrapper over `tinker_cookbook.weights` (download -> build -> publish), plus:
- one Hub repo per training run, one *branch per checkpoint* (`main` = the one you pick as final), so the
  training-dynamics analysis can load any step with `revision="step-0040"`;
- a `tinker_checkpoint.json` provenance file in every upload (source tinker path, base model, format);
- private repos by default.

Formats:
- "adapter" (default): PEFT LoRA adapter, ~100s of MB. Load with `PeftModel.from_pretrained(base, repo,
  revision=...)` for activation extraction, or serve with vLLM `--lora-modules`.
- "merged": LoRA merged into full bf16 weights (~18 GB for Qwen3.5-9B). Needs torch + ~20 GB disk.
- "raw": Tinker's own adapter files, untouched (useful as a backup; not directly loadable by PEFT).

Any Tinker checkpoint path works (tinker-cookbook >= 0.8): `tinker://<run>/sampler_weights/<name>` (what evals
sample from), `.../weights/<name>` (save_state) or `.../external_weights/<name>`.

Only the download step talks to Tinker (TINKER_API_KEY, personal account, see infra/config.py). Building and
uploading are local, and `upload_folder` needs only `huggingface_hub`, so it works on any GPU box. The Hub
uses HF_TOKEN from .env or a cached `hf auth login`.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

FORMATS = ("adapter", "merged", "raw")
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B"


@dataclass
class ExportSpec:
    tinker_path: str
    base_model: str = DEFAULT_BASE_MODEL
    fmt: str = "adapter"
    notes: dict = field(default_factory=dict)  # free-form, e.g. {"run": "sorh-sft-v1", "step": 40}

    def __post_init__(self) -> None:
        if self.fmt not in FORMATS:
            raise ValueError(f"fmt must be one of {FORMATS}, got {self.fmt!r}")
        if not self.tinker_path.startswith("tinker://"):
            raise ValueError(f"not a tinker:// path: {self.tinker_path!r}")


def export_checkpoint(spec: ExportSpec, out_dir: Path) -> Path:
    """Download `spec.tinker_path` and build it in `spec.fmt` under `out_dir`. Returns the folder to upload."""
    from tinker_cookbook import weights

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    if not (raw_dir / "adapter_config.json").exists():
        weights.download(tinker_path=spec.tinker_path, output_dir=str(raw_dir))

    if spec.fmt == "raw":
        final = raw_dir
    elif spec.fmt == "adapter":
        final = out_dir / "peft"
        if not final.exists():
            weights.build_lora_adapter(base_model=spec.base_model, adapter_path=str(raw_dir), output_path=str(final))
    else:
        final = out_dir / "merged"
        if not final.exists():
            weights.build_hf_model(base_model=spec.base_model, adapter_path=str(raw_dir), output_path=str(final))

    _write_provenance(final, spec)
    return final


def _write_provenance(folder: Path, spec: ExportSpec) -> None:
    meta = asdict(spec) | {"exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (folder / "tinker_checkpoint.json").write_text(json.dumps(meta, indent=2) + "\n")


def upload_folder(
    folder: Path,
    repo_id: str,
    *,
    revision: str | None = None,
    private: bool = True,
    base_model: str = DEFAULT_BASE_MODEL,
    commit_message: str | None = None,
    repo_type: str = "model",
) -> str:
    """Upload any local folder to `repo_id` (created private if missing). Needs only `huggingface_hub`, so it
    also works on a GPU box without Tinker: use repo_type="dataset" for activation caches, probe directions,
    labels, etc. `revision` names a branch, created from `main` if missing; None uploads to `main`.
    Returns the URL of the uploaded revision."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    if revision and revision != "main":
        api.create_branch(repo_id=repo_id, branch=revision, repo_type=repo_type, exist_ok=True)

    if repo_type == "model" and not (folder / "README.md").exists():
        _write_model_card(folder, repo_id, base_model)

    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type=repo_type, revision=revision,
                      commit_message=commit_message or f"Upload {folder.name}")
    prefix = "datasets/" if repo_type == "dataset" else ""
    suffix = f"/tree/{revision}" if revision and revision != "main" else ""
    return f"https://huggingface.co/{prefix}{repo_id}{suffix}"


def _write_model_card(folder: Path, repo_id: str, base_model: str) -> None:
    """tinker_cookbook's card when it's installed; otherwise a minimal one, so uploads don't depend on it."""
    try:
        from tinker_cookbook.weights import ModelCardConfig, generate_model_card
    except ImportError:
        (folder / "README.md").write_text(f"---\nbase_model: {base_model}\n---\n\n# {repo_id}\n")
        return
    card = generate_model_card(config=ModelCardConfig(base_model=base_model), repo_id=repo_id, model_path=str(folder))
    card.save(str(folder / "README.md"))


def publish_checkpoint(
    spec: ExportSpec,
    repo_id: str,
    *,
    revision: str | None = None,
    private: bool = True,
    workdir: Path | None = None,
    keep: bool = False,
) -> str:
    """Export one Tinker checkpoint and upload it. Local files go in `workdir` (a temp dir if None) and are
    deleted after upload unless `keep`."""
    tmp = Path(tempfile.mkdtemp(prefix="hf-export-")) if workdir is None else workdir
    try:
        folder = export_checkpoint(spec, tmp)
        return upload_folder(folder, repo_id, revision=revision, private=private, base_model=spec.base_model,
                             commit_message=f"{spec.fmt} from {spec.tinker_path}")
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)
