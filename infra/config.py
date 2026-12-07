"""One place for which accounts and Modal objects this repo uses. Stdlib only, so it imports anywhere.

Tinker is billed to the personal account only:
- locally, from TINKER_API_KEY in .env (loaded with override=True, so a key exported in the shell
  can't silently bill another account);
- on Modal, from the one Modal Secret below.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The only Modal Secret this repo attaches. It holds TINKER_API_KEY for the personal Tinker account.
MODAL_TINKER_SECRET = "tinker-api-personal"

MODAL_APP_PREFIX = "rh-monitoring"
RUNS_VOLUME_NAME = "rh-monitoring-runs"   # job outputs on Modal; pulled to ./runs
RUNS_MOUNT = "/runs"
HF_CACHE_VOLUME_NAME = "rh-monitoring-hf-cache"   # HF_HOME for GPU jobs, so weights download once
HF_CACHE_MOUNT = "/hf-cache"

BASE_MODEL = "Qwen/Qwen3.5-9B"


def load_env() -> None:
    """Load .env, letting it override the shell. No-op inside Modal (no .env is shipped there)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env", override=True)


def runs_dir() -> Path:
    """Where jobs write outputs: the Modal Volume when running on Modal, ./runs locally."""
    return Path(os.environ.get("RH_RUNS_DIR", ROOT / "runs"))


def key_fingerprint(var: str = "TINKER_API_KEY") -> str:
    """Last 4 characters of a key, to confirm which account is in use without printing the key."""
    v = os.environ.get(var, "")
    return f"...{v[-4:]}" if len(v) >= 8 else "(not set)"
