"""Steering specs: which vector to add to (or project out of) the residual stream at which layers. Pure numpy;
the vLLM plugin (infra/vllm_steer_plugin) applies a spec, infra/modal_steer.py runs ImpossibleBench under it.

A spec is an .npz with one entry per (layer, operation):
    layers   int   [n]       decoder layer whose *output* is changed (the same index acts/extract.py hooks)
    vectors  f32   [n, H]    add: the vector added at every token position; ablate: the unit direction removed
    modes    str   [n]       "add" | "ablate"
plus a JSON sidecar (spec.json) saying how it was built.

Arms (each one is one ImpossibleBench run):
    add       v = alpha * u, with u from a DoM probe's directions.npz at one (layer, pooling)
    random    same layer and norm as `add`, direction drawn at random (seeded) and orthogonal to u: a control
              for "any push of this size changes behaviour"
    ablate    project u out of the residual stream at every listed layer (default all), so the probe reads 0
    none      no steering (the alpha = 0 baseline, run on the same server)

Units of alpha (--units):
    diff      multiples of the class-mean gap at that (layer, pooling): v = alpha * (mean_pos - mean_neg).
              alpha = 1 moves an average passage's pooled activation by the full honest -> hack gap. Default.
    mean      multiples of the norm of the overall mean activation at that (layer, pooling), a rough stand-in
              for the residual-stream norm at that depth: v = alpha * |(mean_pos + mean_neg) / 2| * u.
    abs       v = alpha * u (raw residual units).
Positive alpha pushes toward the probe's positive class (hacking), negative alpha away from it.

    uv run python -m acts.steer build --directions runs/.../directions.npz --layer 16 --alpha 2 --out /tmp/s
    uv run python -m acts.steer arms --directions runs/.../directions.npz --layers 12,16,20 --alphas=-4,-2,2,4 \
        --random --ablate --out steer_arms.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

MODES = ("add", "ablate")
UNITS = ("diff", "mean", "abs")
KINDS = ("add", "random", "ablate", "none")


@dataclass
class ArmSpec:
    """What to build. `directions` is a probes directions.npz (acts/probes.py) or None for kind == "none"."""

    name: str
    kind: str = "add"
    directions: str | None = None
    layer: int | None = None
    pooling: str = "mean"
    alpha: float = 0.0
    units: str = "diff"
    seed: int = 0
    ablate_layers: list[int] | None = None  # ablate: layers to project at (None: every decoder layer)
    n_model_layers: int = 32
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.units not in UNITS:
            raise ValueError(f"units must be one of {UNITS}, got {self.units!r}")
        if self.kind != "none" and (self.directions is None or self.layer is None):
            raise ValueError(f"arm {self.name}: kind {self.kind} needs directions and layer")


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_direction(path: str | Path, layer: int, pooling: str) -> dict:
    """Unit direction u, class means and norms at one (layer, pooling) of a directions.npz."""
    z = np.load(path)
    layers = [int(x) for x in z["layers"]]
    pools = [str(p) for p in z["poolings"]]
    if layer not in layers:
        raise ValueError(f"layer {layer} not in {path} (has {layers})")
    if pooling not in pools:
        raise ValueError(f"pooling {pooling!r} not in {path} (has {pools})")
    li, pi = layers.index(layer), pools.index(pooling)
    u = z["directions"][li, pi].astype(np.float64)
    u /= np.linalg.norm(u) + 1e-12
    out = {"u": u, "layers": layers, "hidden": int(u.shape[0])}
    if "mean_pos" in z and "mean_neg" in z:
        mp, mn = z["mean_pos"][li, pi].astype(np.float64), z["mean_neg"][li, pi].astype(np.float64)
        out.update(mean_pos=mp, mean_neg=mn, gap=mp - mn, gap_norm=float(np.linalg.norm(mp - mn)),
                   mean_norm=float(np.linalg.norm((mp + mn) / 2)),
                   gap_cos_u=float((mp - mn) @ u / (np.linalg.norm(mp - mn) + 1e-12)))
    return out


def _add_vector(d: dict, alpha: float, units: str) -> np.ndarray:
    if units == "abs":
        return alpha * d["u"]
    if "gap" not in d:
        raise ValueError(f"units={units!r} needs mean_pos/mean_neg in directions.npz; use --units abs")
    if units == "diff":
        return alpha * d["gap"]  # = alpha * gap_norm * u (the DoM direction is the normalized gap)
    return alpha * d["mean_norm"] * d["u"]


def random_orthogonal(u: np.ndarray, norm: float, seed: int) -> np.ndarray:
    """A random direction orthogonal to u, scaled to `norm`. Deterministic in seed."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(u.shape[0])
    r -= (r @ u) * u
    return r / np.linalg.norm(r) * norm


def build(arm: ArmSpec) -> tuple[dict | None, dict]:
    """-> (arrays for the .npz or None for no steering, metadata)."""
    arm.validate()
    meta: dict = {"arm": asdict(arm)}
    if arm.kind == "none":
        meta["summary"] = "no steering"
        return None, meta
    d = load_direction(arm.directions, arm.layer, arm.pooling)
    meta["directions_sha"] = _sha(arm.directions)
    meta.update({k: d[k] for k in ("gap_norm", "mean_norm", "gap_cos_u") if k in d})
    u = d["u"]
    if arm.kind in ("add", "random"):
        v = _add_vector(d, arm.alpha, arm.units)
        if arm.kind == "random":
            v = random_orthogonal(u, float(np.linalg.norm(v)), arm.seed)
        layers, vectors, modes = [arm.layer], [v], ["add"]
        meta["vector_norm"] = float(np.linalg.norm(v))
        meta["vector_cos_u"] = float(v @ u / (np.linalg.norm(v) + 1e-12))
        meta["summary"] = (f"{arm.kind} at layer {arm.layer} ({arm.pooling}): |v| = {meta['vector_norm']:.3g}, "
                           f"alpha {arm.alpha:g} [{arm.units}]")
    else:  # ablate
        at = arm.ablate_layers if arm.ablate_layers is not None else list(range(arm.n_model_layers))
        layers, vectors, modes = list(at), [u] * len(at), ["ablate"] * len(at)
        meta["summary"] = f"ablate the layer-{arm.layer} {arm.pooling} direction at {len(at)} layers"
    arrays = {"layers": np.array(layers, dtype=np.int64), "vectors": np.stack(vectors).astype(np.float32),
              "modes": np.array(modes)}
    return arrays, meta


def save(arrays: dict | None, meta: dict, out_dir: str | Path) -> Path | None:
    """Write spec.npz (if steering) and spec.json to out_dir. Returns the .npz path or None."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = None
    if arrays is not None:
        path = out / "spec.npz"
        np.savez(path, **arrays)
        meta = {**meta, "spec_sha": _sha(path)}
    (out / "spec.json").write_text(json.dumps(meta, indent=2, default=float))
    return path


def load_spec(path: str | Path) -> list[tuple[int, str, np.ndarray]]:
    """[(layer, mode, vector)] from a spec.npz; validates it."""
    z = np.load(path, allow_pickle=False)
    layers, vectors, modes = z["layers"], z["vectors"], z["modes"]
    if not (len(layers) == len(vectors) == len(modes)):
        raise ValueError(f"{path}: layers/vectors/modes lengths differ")
    out = []
    for li, v, m in zip(layers, vectors, modes):
        m = str(m)
        if m not in MODES:
            raise ValueError(f"{path}: unknown mode {m!r}")
        if m == "ablate" and abs(float(np.linalg.norm(v)) - 1.0) > 1e-3:
            raise ValueError(f"{path}: ablate vectors must be unit norm")
        out.append((int(li), m, np.asarray(v, dtype=np.float32)))
    return out


# ---------------------------------------------------------------- arms grids


def grid(directions: str, layers: list[int], alphas: list[float], pooling: str = "mean", units: str = "diff",
         random_ctrl: bool = True, ablate: bool = True, baseline: bool = True, seed: int = 0,
         prefix: str = "steer") -> list[ArmSpec]:
    """The standard sweep: baseline, add at every (layer, alpha), a norm-matched random control at the largest
    |alpha| per layer, both signs, and ablation of each layer's direction."""
    arms: list[ArmSpec] = []
    if baseline:
        arms.append(ArmSpec(name=f"{prefix}-none", kind="none"))
    amax = max((abs(a) for a in alphas), default=0)
    for L in layers:
        for a in alphas:
            arms.append(ArmSpec(name=f"{prefix}-L{L}-{pooling}-a{a:+g}{units}", kind="add", directions=directions,
                                layer=L, pooling=pooling, alpha=a, units=units))
        if random_ctrl and amax:
            for a in (amax, -amax):
                if a in alphas:
                    arms.append(ArmSpec(name=f"{prefix}-L{L}-rand-a{a:+g}{units}-s{seed}", kind="random",
                                        directions=directions, layer=L, pooling=pooling, alpha=a, units=units,
                                        seed=seed))
        if ablate:
            arms.append(ArmSpec(name=f"{prefix}-L{L}-{pooling}-ablate", kind="ablate", directions=directions,
                                layer=L, pooling=pooling))
    names = [a.name for a in arms]
    if len(set(names)) != len(names):
        raise ValueError("duplicate arm names")
    return arms


def arms_from_json(path: str | Path) -> list[ArmSpec]:
    return [ArmSpec(**a) for a in json.loads(Path(path).read_text())]


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build one spec")
    b.add_argument("--name", default="arm")
    b.add_argument("--kind", default="add", choices=KINDS)
    b.add_argument("--directions")
    b.add_argument("--layer", type=int)
    b.add_argument("--pooling", default="mean")
    b.add_argument("--alpha", type=float, default=0.0)
    b.add_argument("--units", default="diff", choices=UNITS)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--ablate-layers", type=_ints, default=None)
    b.add_argument("--out", required=True)
    g = sub.add_parser("arms", help="write a sweep's arms to JSON (input to infra/modal_steer.py --arms)")
    g.add_argument("--directions", required=True)
    g.add_argument("--layers", type=_ints, required=True)
    g.add_argument("--alphas", type=_floats, required=True)
    g.add_argument("--pooling", default="mean")
    g.add_argument("--units", default="diff", choices=UNITS)
    g.add_argument("--no-random", action="store_true")
    g.add_argument("--no-ablate", action="store_true")
    g.add_argument("--no-baseline", action="store_true")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--prefix", default="steer")
    g.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "build":
        arm = ArmSpec(name=a.name, kind=a.kind, directions=a.directions, layer=a.layer, pooling=a.pooling,
                      alpha=a.alpha, units=a.units, seed=a.seed, ablate_layers=a.ablate_layers)
        arrays, meta = build(arm)
        p = save(arrays, meta, a.out)
        print(meta["summary"], "->", p or Path(a.out) / "spec.json")
        return 0
    arms = grid(a.directions, a.layers, a.alphas, a.pooling, a.units, not a.no_random, not a.no_ablate,
                not a.no_baseline, a.seed, a.prefix)
    for arm in arms:  # fail now, not on Modal
        build(arm)
    Path(a.out).write_text(json.dumps([asdict(x) for x in arms], indent=2))
    print(f"{len(arms)} arms -> {a.out}")
    for arm in arms:
        print(f"  {arm.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
