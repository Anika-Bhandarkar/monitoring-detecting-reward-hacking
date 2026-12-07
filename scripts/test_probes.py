"""Local, free test of acts/probes.py on synthetic activations written in the real store format.

    uv run python scripts/test_probes.py

Plants a class signal in one layer (mean pooling only) of fake rollouts and checks that:
  1. auroc() is right on hand-checkable cases (perfect, reversed, ties, missing class);
  2. the streaming sweep finds the signal (AUROC ~1 at the planted layer/pooling, ~0.5 elsewhere);
  3. the streaming sweep's held-out scores equal the in-memory cv_dom on the same folds;
  4. folds never split a rollout, and the CLI writes results/directions/scores.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from acts.probes import assign_folds, auroc, cv_dom, load_rows, sweep  # noqa: E402
from acts.store import POOLINGS, build_index, write_rollout  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def make_store(d: Path, n_roll=12, layers=(0, 1, 2), H=32, signal_layer=1, seed=0) -> None:
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=H)
    direction /= np.linalg.norm(direction)
    for r in range(n_roll):
        uuid = f"roll{r:02d}"
        P = int(rng.integers(6, 12))
        chans = ["reasoning" if i % 2 == 0 else "tool_call" for i in range(P)]
        acts = rng.normal(size=(P, len(layers), len(POOLINGS), H)).astype(np.float32)
        acts += rng.normal(size=(1, 1, 1, H)) * 0.5  # per-rollout offset: why folds must be grouped
        for i, c in enumerate(chans):
            if c == "reasoning":
                acts[i, layers.index(signal_layer), 0] += 3.0 * direction
        rows = [{"passage_id": f"{uuid}:{i}:{c}", "sample_uuid": uuid, "channel": c, "turn": i, "n_tokens": 10,
                 "exact": True} for i, c in enumerate(chans)]
        write_rollout(d, uuid, torch.from_numpy(acts).to(torch.float16), rows)
    build_index(d)
    (d / "meta.json").write_text(json.dumps({"layers": list(layers), "poolings": list(POOLINGS), "hidden": H}))


def main() -> int:
    # 1. auroc
    check("auroc perfect", auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0)
    check("auroc reversed", auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0)
    check("auroc all ties", auroc([0.5] * 4, [0, 1, 0, 1]) == 0.5)
    check("auroc one tie", abs(auroc([0.1, 0.5, 0.5, 0.9], [0, 0, 1, 1]) - 0.875) < 1e-12)
    check("auroc missing class -> nan", np.isnan(auroc([0.1, 0.2], [1, 1])))

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "run" / "acts" / "fake"
        make_store(d)
        rows, meta = load_rows([d])
        y = np.array([r["channel"] == "reasoning" for r in rows])
        out = sweep(rows, y, meta, k=4, seed=0)
        res = out["results"]

        # 2. finds the planted signal
        hit = res["1/mean"]["auroc_mean"]
        others = [v["auroc_mean"] for k, v in res.items() if k != "1/mean"]
        check("planted layer/pooling found", hit > 0.97, f"AUROC {hit:.3f}")
        check("other layers near chance", all(0.25 < a < 0.75 for a in others),
              f"{[round(a, 2) for a in others]}")

        # 3. streaming == in-memory
        from acts.store import load_activations

        X, rows2 = load_activations(d, 1, "mean")
        y2 = np.array([r["channel"] == "reasoning" for r in rows2])
        mem = cv_dom(X, y2, [r["sample_uuid"] for r in rows2], k=4, seed=0)
        order = {r["passage_id"]: i for i, r in enumerate(rows2)}
        stream = np.array([out["scores"][i, 1, 0] for i in sorted(range(len(rows)),
                                                                   key=lambda i: order[rows[i]["passage_id"]])])
        diff = np.nanmax(np.abs(stream - mem["scores"]))
        check("streaming scores == in-memory cv_dom", diff < 1e-3, f"max |diff| {diff:.2e}")
        check("streaming AUROC == in-memory", abs(res["1/mean"]["auroc_mean"] - mem["auroc_mean"]) < 1e-6)

        # 4. folds respect rollouts; CLI end to end
        fmap = assign_folds([r["sample_uuid"] for r in rows], y, 4)
        check("each rollout in exactly one fold", len(fmap) == 12 and set(fmap.values()) == {0, 1, 2, 3})
        p = subprocess.run([sys.executable, str(ROOT / "acts" / "probes.py"), "sweep", str(d),
                            "--channels", "reasoning,tool_call", "--folds", "4"], capture_output=True, text=True)
        od = d / "probes" / "channels-reasoning-vs-tool_call"
        ok = p.returncode == 0 and all((od / f).exists() for f in ("results.json", "directions.npz", "cv_scores.npz"))
        check("CLI writes results, directions, scores", ok, p.stderr[-300:] if p.returncode else "")
        if ok:
            best = json.loads((od / "results.json").read_text())["best"]
            check("CLI best = planted", (best["layer"], best["pooling"]) == (1, "mean"), str(best["layer"]))
            dirs = np.load(od / "directions.npz")
            check("directions shape [L, P, H], unit norm", dirs["directions"].shape == (3, 2, 32) and
                  np.allclose(np.linalg.norm(dirs["directions"], axis=-1), 1, atol=1e-4))

    print(f"\n{'all passed' if not FAILS else f'{len(FAILS)} failed: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
