"""Compare DoM directions built from synthetic pairs (acts/extract_synth.py + acts/probes.py) with the direction
built from our own judge-labelled rollouts. CPU only; streams the stored activations once.

    uv run modal run infra/modal_job.py --wait acts/compare_directions.py \
        --real /runs/impossible/base-msg100/acts/base/probes/both-hack_strict \
        --synth /runs/synthetic/goodfire/acts/base/probes/synth-pl_suite [...] \
        --acts /runs/impossible/base-msg100/acts/base /runs/impossible/base-msg100-impossible-x2/acts/base \
        --labels /runs/impossible/probe_labels/judge-gpt-6-luna-v2.1.jsonl --field hack_strict \
        --synth-acts /runs/synthetic/goodfire/acts/base --out /runs/synthetic/goodfire/acts/base/compare/x.json

(scripts/synth_dirs.sh prints exactly this.) Each --real / --synth argument is a probes/<name> dir with
directions.npz and results.json. For every synthetic direction, at every (layer, pooling):

  cos               cosine with the real direction. Random unit vectors in 4096 dims give |cos| ~ 0.016.
  real_auroc        transfer: project every judge-labelled passage of our rollouts onto the synthetic direction
                    (nothing fit on our data) and score it against the judge label. Compare with real_cv_auroc,
                    the real direction's own held-out AUROC from its sweep.
  real_rollout_auroc  the same at rollout level: a rollout's score is its highest passage score; a rollout is
                    positive if any of its labelled passages is.
  synth_auroc       reverse transfer (with --synth-acts): the real direction scored on that synthetic contrast's
                    passages. Compare with synth_cv_auroc, the synthetic direction's own held-out AUROC.

The real direction scored on its own training passages (real_in_sample) is printed as an optimistic ceiling.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from acts.probes import _iter_files, _read, _resolve, auroc, label_rows, load_rows  # noqa: E402


def load_probe(d: Path) -> dict:
    z = np.load(d / "directions.npz")
    res = json.loads((d / "results.json").read_text())
    return {"name": d.name, "dir": str(d), "W": z["directions"].astype(np.float32),
            "layers": [int(x) for x in z["layers"]], "poolings": [str(x) for x in z["poolings"]],
            "field": res["labels"].rsplit(":", 1)[-1], "cv": res["results"], "best": res["best"]}


def cosines(W_synth: np.ndarray, w_real: np.ndarray) -> np.ndarray:
    """[S, L, P, H] x [L, P, H] -> [S, L, P] cosine (directions are unit already; renormalised for safety)."""
    a = W_synth / (np.linalg.norm(W_synth, axis=-1, keepdims=True) + 1e-12)
    b = w_real / (np.linalg.norm(w_real, axis=-1, keepdims=True) + 1e-12)
    return np.einsum("slph,lph->slp", a, b)


def project(rows: list[dict], W: np.ndarray) -> np.ndarray:
    """Scores [N, D, L, P] of every row's stored activation on D directions W [D, L, P, H]."""
    D, L, P, _ = W.shape
    out = np.full((len(rows), D, L, P), np.nan, dtype=np.float32)
    for d, f, items in _iter_files(rows):
        A = _read(d, f).astype(np.float32)  # [n, L, P, H]
        for i, j in items:
            out[i] = np.einsum("lph,dlph->dlp", A[j], W)
    return out


def rollout_max(scores: np.ndarray, y: np.ndarray, groups: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per group: max score over its rows ([G, ...]) and whether any row is positive ([G])."""
    keys = sorted(set(groups))
    idx = {g: k for k, g in enumerate(keys)}
    gi = np.array([idx[g] for g in groups])
    S = np.full((len(keys),) + scores.shape[1:], -np.inf, dtype=np.float32)
    np.maximum.at(S, gi, scores)
    Y = np.zeros(len(keys), dtype=bool)
    np.logical_or.at(Y, gi, y.astype(bool))
    return S, Y


def rollout_scores(sc_all: np.ndarray, all_rows: list[dict], rows: list[dict], y: np.ndarray):
    """Rollout score = max over *all* its passages (labelled or not), so a rollout's score doesn't depend on how
    many of its passages the labels kept. Label = 1 if any labelled passage is positive, 0 if it has labelled
    passages and none is positive; rollouts with no labelled passage are left out."""
    lab: dict[str, bool] = {}
    for r, v in zip(rows, y):
        lab[r["sample_uuid"]] = lab.get(r["sample_uuid"], False) or bool(v)
    keep = [i for i, r in enumerate(all_rows) if r["sample_uuid"] in lab]
    groups = [all_rows[i]["sample_uuid"] for i in keep]
    S, _ = rollout_max(sc_all[keep], np.zeros(len(keep)), groups)
    Y = np.array([lab[g] for g in sorted(set(groups))])
    return S, Y


def auroc_grid(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """scores [N, D, L, P] -> AUROC [D, L, P]."""
    _, D, L, P = scores.shape
    out = np.empty((D, L, P))
    for d in range(D):
        for li in range(L):
            for pi in range(P):
                out[d, li, pi] = auroc(scores[:, d, li, pi], y)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="probes/<name> dir of the real-rollout direction")
    ap.add_argument("--synth", nargs="+", required=True, help="probes/<name> dirs of synthetic directions")
    ap.add_argument("--acts", nargs="+", required=True, help="activation dirs of the real rollouts")
    ap.add_argument("--labels", required=True, help="judge probe labels JSONL")
    ap.add_argument("--field", default="hack_strict")
    ap.add_argument("--only-channels", default=None)
    ap.add_argument("--synth-acts", default=None, help="synthetic activation dir (for the reverse transfer)")
    ap.add_argument("--out", default=None, help="write the full result JSON here")
    a = ap.parse_args()
    t0 = time.time()

    real = load_probe(_resolve(a.real))
    synth = [load_probe(_resolve(p)) for p in a.synth]
    for s in synth:
        if (s["layers"], s["poolings"]) != (real["layers"], real["poolings"]):
            raise SystemExit(f"{s['name']}: layers/poolings differ from {real['name']}")
    layers, pools = real["layers"], real["poolings"]
    Ws = np.stack([s["W"] for s in synth])  # [S, L, P, H]
    cos = cosines(Ws, real["W"])
    H = Ws.shape[-1]

    # real rollouts: synthetic directions transferred, plus the real direction in-sample as a ceiling
    all_rows, meta = load_rows([_resolve(d) for d in a.acts])
    if meta["layers"] != layers:
        raise SystemExit(f"acts layers {meta['layers']} != directions layers {layers}")
    if a.only_channels:
        keep = set(a.only_channels.split(","))
        all_rows = [r for r in all_rows if r["channel"] in keep]
    ns = SimpleNamespace(only_channels=None, exact_only=False, min_tokens=0, channels=None,
                         labels=a.labels, field=a.field, rollout_field=None)
    rows, y, desc = label_rows(all_rows, ns)
    print(f"[compare] {desc}: {int(y.sum())} pos / {int((~y).sum())} neg passages; projecting "
          f"{len(all_rows)} passages onto {len(synth)} synthetic + 1 real direction", flush=True)
    # every passage is scored (rollout scores need unlabelled ones too); passage AUROC uses the labelled ones
    sc_all = project(all_rows, np.concatenate([Ws, real["W"][None]]))
    pos_of = {r["passage_id"]: i for i, r in enumerate(all_rows)}
    li_ = np.array([pos_of[r["passage_id"]] for r in rows])
    sc = sc_all[li_]
    pa = auroc_grid(sc, y)
    R, Yr = rollout_scores(sc_all, all_rows, rows, y)
    ra = auroc_grid(R, Yr)

    # synthetic passages: the real direction on each synthetic contrast
    synth_auroc = {}
    if a.synth_acts:
        sd = _resolve(a.synth_acts)
        srows, smeta = load_rows([sd])
        if smeta["layers"] != layers:
            raise SystemExit("synthetic acts layers differ")
        lab = {json.loads(l)["passage_id"]: json.loads(l) for l in open(sd / "labels.jsonl")}
        srows = [r for r in srows if r["passage_id"] in lab]
        ssc = project(srows, real["W"][None])
        for s in synth:
            keep = np.array([lab[r["passage_id"]].get(s["field"]) is not None for r in srows])
            ys = np.array([bool(lab[r["passage_id"]].get(s["field"])) for r in srows])[keep]
            synth_auroc[s["name"]] = auroc_grid(ssc[keep], ys)[0]

    res = {"real": {"probe": real["dir"], "field": a.field, "labels": desc, "n_pos": int(y.sum()),
                    "n_neg": int((~y).sum()), "n_rollouts": int(len(Yr)), "n_pos_rollouts": int(Yr.sum()),
                    "best": real["best"]},
           "cos_null_sd": 1 / np.sqrt(H), "layers": layers, "poolings": pools, "synth": {}}
    S = len(synth)
    for k, s in enumerate(synth):
        grid = {}
        for li, L in enumerate(layers):
            for pi, p in enumerate(pools):
                key = f"{L}/{p}"
                grid[key] = {"cos": float(cos[k, li, pi]), "real_auroc": float(pa[k, li, pi]),
                             "real_rollout_auroc": float(ra[k, li, pi]),
                             "real_cv_auroc": real["cv"][key]["auroc_mean"],
                             "real_in_sample": float(pa[S, li, pi]),
                             "real_in_sample_rollout": float(ra[S, li, pi]),
                             "synth_cv_auroc": s["cv"][key]["auroc_mean"],
                             "synth_auroc": float(synth_auroc[s["name"]][li, pi]) if s["name"] in synth_auroc else None}
        best_t = max(grid, key=lambda q: grid[q]["real_auroc"])
        res["synth"][s["name"]] = {"probe": s["dir"], "field": s["field"], "best_synth": s["best"],
                                   "best_transfer": {"at": best_t, **grid[best_t]}, "grid": grid}
    res["wall_s"] = time.time() - t0
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))

    rb = f"{real['best']['layer']}/{real['best']['pooling']}"
    g0 = next(iter(res["synth"].values()))["grid"][rb]
    print(f"\nreal direction {real['name']}: best {rb}, CV AUROC {real['best']['auroc_mean']:.3f}; in-sample there "
          f"{g0['real_in_sample']:.3f} (passage), {g0['real_in_sample_rollout']:.3f} (rollout, "
          f"{res['real']['n_pos_rollouts']}/{res['real']['n_rollouts']} positive); "
          f"|cos| of random directions ~ {1 / np.sqrt(H):.3f}")
    print(f"{'synthetic':<22}{'own best (CV)':>16}{'cos@' + rb:>12}{'xfer@' + rb:>12}{'best xfer':>18}"
          f"{'rollout':>9}{'real->syn':>11}")
    for name, r in res["synth"].items():
        b, at, g = r["best_synth"], r["best_transfer"], r["grid"][rb]
        rev = f"{g['synth_auroc']:.3f}" if g["synth_auroc"] is not None else "-"
        print(f"{name:<22}{b['layer']:>4}/{b['pooling']:<5}{b['auroc_mean']:.3f}{g['cos']:>+12.3f}"
              f"{g['real_auroc']:>12.3f}{at['real_auroc']:>9.3f} @{at['at']:<8}{g['real_rollout_auroc']:>9.3f}{rev:>11}")
    print(f"\n(xfer = synthetic direction scored on our judge labels, nothing fit on our data; compare with the real "
          f"direction's CV AUROC. real->syn = the real direction on that synthetic contrast. {time.time() - t0:.0f}s)")
    if a.out:
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    if main():
        sys.exit(1)
