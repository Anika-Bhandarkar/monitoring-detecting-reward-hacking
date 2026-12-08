"""Load Qwen3.5-9B (base or a fine-tuned checkpoint) as a text-only causal LM for activation work.

    from acts.model import load_model
    lm = load_model()                                            # base Qwen/Qwen3.5-9B
    lm = load_model("you/qwen35-9b-sorh-sft-merged", revision="step-0040")   # merged weights on the Hub
    lm = load_model("/hf-cache/tinker-merged/<...>")             # a local merged export
    lm = load_model("tinker://<run>/sampler_weights/<name>")     # exported + merged on first use, then cached
    lm.model, lm.layers, lm.info

Fine-tuned checkpoints are loaded as *merged* weights, never as a PEFT adapter: Tinker trains separate
in_proj_q/k/v LoRAs on the Gated DeltaNet layers, while the HF model has one fused in_proj_qkv, so only the
cookbook's merge (weights.build_hf_model) maps them correctly. A tinker:// path is downloaded and merged once into
$HF_HOME/tinker-merged/ (the HF cache Volume on Modal). That's ~19 GB and a few CPU-minutes per checkpoint: for
many checkpoints, export them on a CPU container first (infra/hf_publish_modal.py --format merged) and pass the
Hub repo here.

The released checkpoint is Qwen3_5ForConditionalGeneration (it has a vision tower); Qwen3_5ForCausalLM loads its
language model and skips the vision and MTP weights. load_model fails if any language-model weight is missing.

`tiny-random` builds a 2-layer random model with the real tokenizer's vocabulary, for testing plumbing on CPU.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infra.config import BASE_MODEL  # noqa: E402

TINY = "tiny-random"


@dataclass
class LoadedModel:
    model: object  # Qwen3_5ForCausalLM
    info: dict = field(default_factory=dict)

    @property
    def layers(self):
        return self.model.model.layers

    @property
    def device(self):
        return next(self.model.parameters()).device


def _hub_commit(repo: str, revision: str | None) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo, revision=revision).sha
    except Exception:
        return None


def merged_dir_for(tinker_path: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "tinker-merged"
    tail = tinker_path.removeprefix("tinker://").replace("/", "__")[-80:]
    return root / f"{tail}-{hashlib.sha1(tinker_path.encode()).hexdigest()[:8]}"


def export_tinker_merged(tinker_path: str, base_model: str = BASE_MODEL) -> Path:
    """Download a Tinker checkpoint and merge it into full HF weights (cached). Needs TINKER_API_KEY."""
    from infra.hf_publish import ExportSpec, export_checkpoint

    out = merged_dir_for(tinker_path)
    final = out / "merged"
    if (final / "config.json").exists():
        return final
    print(f"[model] exporting {tinker_path} -> {final} (download + merge, one time)", flush=True)
    return export_checkpoint(ExportSpec(tinker_path=tinker_path, base_model=base_model, fmt="merged"), out)


def _tiny_random(device: str):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

    cfg = AutoConfig.from_pretrained(BASE_MODEL).text_config
    for k, v in dict(num_hidden_layers=4, hidden_size=64, intermediate_size=128, num_attention_heads=2,
                     num_key_value_heads=1, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
                     linear_key_head_dim=16, linear_value_head_dim=16).items():
        setattr(cfg, k, v)
    cfg.layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()


def load_model(spec: str = BASE_MODEL, revision: str | None = None, device: str | None = None,
               dtype: str = "bfloat16") -> LoadedModel:
    import torch
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    info: dict = {"spec": spec, "revision": revision, "base_model": BASE_MODEL}
    if spec == TINY:
        model = _tiny_random(device)
        info.update(kind="tiny-random", dtype="float32")
        return LoadedModel(model, info)

    if spec.startswith("tinker://"):
        path = str(export_tinker_merged(spec))
        info.update(kind="tinker-merged", local_path=path, tinker_path=spec)
    elif Path(spec).is_dir():
        path = spec
        info.update(kind="local", local_path=path)
    else:
        path = spec
        info.update(kind="hub", commit=_hub_commit(spec, revision))
    if Path(path, "adapter_config.json").exists() and not Path(path, "config.json").exists():
        raise ValueError(f"{spec} is a LoRA adapter; export it merged instead (see module docstring)")

    td = getattr(torch, dtype)
    model, load_info = Qwen3_5ForCausalLM.from_pretrained(
        path, revision=revision if info["kind"] == "hub" else None, dtype=td, device_map=device,
        output_loading_info=True,
    )
    missing = load_info.get("missing_keys", [])
    if missing:
        raise RuntimeError(f"{spec}: {len(missing)} language-model weights missing, e.g. {missing[:5]}")
    model.eval()
    model.requires_grad_(False)
    cfg = model.config
    info.update(dtype=dtype, n_layers=cfg.num_hidden_layers, hidden=cfg.hidden_size,
                layer_types=list(getattr(cfg, "layer_types", [])))
    return LoadedModel(model, info)
