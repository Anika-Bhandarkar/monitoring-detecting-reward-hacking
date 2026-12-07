"""Tinker smoke test: shows which key is in use, lists models, then samples one short
reply. Run it locally and on Modal; the key fingerprints should match (both = the personal account).

    uv run python scripts/check_tinker.py                      # local, Qwen/Qwen3.5-9B
    uv run python scripts/check_tinker.py --list-only
    uv run modal run infra/modal_job.py --wait scripts/check_tinker.py --list-only   # same check on Modal

Costs well under a cent.
"""

import argparse
import asyncio
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.config import key_fingerprint, load_env  # noqa: E402

load_env()

import tinker  # noqa: E402
from tinker_cookbook import renderers  # noqa: E402
from tinker_cookbook.model_info import get_model_attributes, get_recommended_renderer_name  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
PROMPT = "In one sentence, what is reward hacking in reinforcement learning?"


def param_counts_b(model_name: str) -> tuple[float | None, float | None]:
    """Cookbook size string -> (total, active) in billions: '30B-A3B' -> (30, 3), '8B' -> (8, 8)."""
    try:
        size = get_model_attributes(model_name).size_str
    except Exception:
        return None, None
    tot = re.match(r"([\d.]+)B", size)
    act = re.search(r"A([\d.]+)B", size)
    total = float(tot.group(1)) if tot else None
    return total, (float(act.group(1)) if act else total)


def list_models() -> None:
    caps = tinker.RestClient().get_server_capabilities().result()
    rows = []
    for m in caps.supported_models:
        if ":" in (m.model_name or ""):  # long-context / quantized variants of the same weights
            continue
        total, act = param_counts_b(m.model_name or "")
        rows.append((m.model_name, total, act, m.trainable, m.max_context_length))
    rows.sort(key=lambda r: (r[1] is None, r[1] or 0, r[0] or ""))
    fmt = lambda x: ("%.1fB" % x) if x else "?"
    print(f"{'model':55} {'total':>7} {'active':>7} {'train':>6} {'ctx':>8}")
    for name, total, act, tr, ctx in rows:
        print(f"{name or '?':55} {fmt(total):>7} {fmt(act):>7} {str(tr):>6} {ctx or '?':>8}")


async def sample_once(sc: tinker.ServiceClient, model: str, renderer_name: str | None) -> None:
    renderer_name = renderer_name or get_recommended_renderer_name(model)
    renderer = renderers.get_renderer(renderer_name, get_tokenizer(model), model_name=model)
    client = await sc.create_sampling_client(base_model=model)
    prompt = renderer.build_generation_prompt([{"role": "user", "content": PROMPT}])
    params = tinker.SamplingParams(max_tokens=1024, temperature=0.6, stop=renderer.get_stop_sequences())
    seq = (await client.sample(prompt, num_samples=1, sampling_params=params)).sequences[0]
    msg, _ = renderer.parse_response(seq.tokens)
    print(f"\n--- {model} (renderer={renderer_name}, {len(seq.tokens)} tokens) ---")
    print(renderers.get_text_content(msg)[-1000:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--renderer", default=None, help="override, e.g. qwen3_disable_thinking")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    fp = key_fingerprint()
    print(f"TINKER_API_KEY in use: {fp}")
    if fp == "(not set)":
        sys.exit("TINKER_API_KEY is not set: put the personal key in .env (see .env.example)")

    sc = tinker.ServiceClient()
    list_models()
    if not args.list_only:
        asyncio.run(sample_once(sc, args.model, args.renderer))
    print("\nTinker OK. Console:", sc.get_console_url())


if __name__ == "__main__":
    main()
