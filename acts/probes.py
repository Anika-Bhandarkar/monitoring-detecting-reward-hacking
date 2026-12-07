"""Difference-of-means (DoM) probes on extracted passage activations.

A DoM probe at one (layer, pooling) is the unit vector w = normalize(mean(positive) - mean(negative)); a
passage's score is its activation projected onto w. Every (layer, pooling) is evaluated with cross-validation
**grouped by rollout**: all passages of a rollout land in the same fold, because passages within a rollout are
strongly correlated and a passage-level split would leak. Folds are balanced so rollouts that contain positives
spread across folds.

    # plumbing check: reasoning vs tool-call passages (AUROC should be ~1 at most layers)
    uv run python acts/probes.py sweep runs/impossible/pilot-base-msg50/acts/base --channels reasoning,tool_call

    # judge labels: JSONL keyed by passage_id, positive where the field is truthy (null/missing = excluded)
    uv run python acts/probes.py sweep <acts dir> [<acts dir> ...] --labels judge.jsonl --field is_hack

    # rollout-level proxy: every passage inherits its rollout's field from the run's rollouts.jsonl
    uv run python acts/probes.py sweep <acts dir> --rollout-field test_py_modified_any_submission

    # on Modal (CPU, reads the runs Volume):
    uv run modal run infra/modal_job.py --wait acts/probes.py sweep impossible/pilot-base-msg50/acts/base \
        --channels reasoning,tool_call

Filters: --only-channels (restrict which passages enter, e.g. reasoning only), --exact-only (drop passages from
turns that don't re-render exactly), --min-tokens.

Writes <first acts dir>/probes/<name>/:
    results.json         AUROC per (layer, pooling): mean and std over folds, per fold, and over pooled test scores
    directions.npz       DoM fitted on *all* labelled passages: unit directions [L, P, H], class means, layers
    cv_scores.npz        held-out score of every passage at every (layer, pooling), plus passage_ids and labels

Library use (small data, in memory):
    from acts.probes import fit_dom, cv_dom, auroc
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from infra.config import runs_dir  # noqa: E402

# ---------------------------------------------------------------- core math


def auroc(scores: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U), ties averaged. nan if a class is missing."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y).astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    avg_rank = (np.cumsum(cnt) - cnt) + (cnt + 1) / 2.0
    ranks = avg_rank[inv]
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def fit_dom(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit difference-of-means direction (positive minus negative)."""
    y = np.asarray(y).astype(bool)
    d = X[y].mean(0) - X[~y].mean(0)
    return d / (np.linalg.norm(d) + 1e-12)


def assign_folds(groups: list[str], y: np.ndarray, k: int, seed: int = 0) -> dict[str, int]:
    """Group -> fold. Groups with any positive are dealt round-robin first, then the rest, each in a
    seed-determined order, so positives spread evenly across folds."""
    y = np.asarray(y).astype(bool)
    has_pos: dict[str, bool] = {}
    for g, v in zip(groups, y):
        has_pos[g] = has_pos.get(g, False) or bool(v)

    def key(g: str) -> str:
        return hashlib.sha1(f"{seed}:{g}".encode()).hexdigest()

    order = sorted([g for g in has_pos if has_pos[g]], key=key) + sorted([g for g in has_pos if not has_pos[g]],
                                                                         key=key)
    return {g: i % k for i, g in enumerate(order)}


def cv_dom(X: np.ndarray, y: np.ndarray, groups: list[str], k: int = 5, seed: int = 0) -> dict:
    """In-memory grouped CV for one feature matrix. Returns per-fold and pooled AUROC and held-out scores."""
    y = np.asarray(y).astype(bool)
    fmap = assign_folds(groups, y, k, seed)
    fold = np.array([fmap[g] for g in groups])
    scores = np.full(len(y), np.nan)
    per = []
    for f in range(k):
        te, tr = fold == f, fold != f
        if not te.any() or y[tr].all() or (~y[tr]).all():
            continue
        w = fit_dom(X[tr], y[tr])
        scores[te] = X[te] @ w
        per.append(auroc(scores[te], y[te]))
    per_ok = [a for a in per if not np.isnan(a)]
    return {"auroc_mean": float(np.mean(per_ok)) if per_ok else float("nan"),
            "auroc_std": float(np.std(per_ok)) if per_ok else float("nan"), "auroc_folds": per,
            "auroc_pooled": auroc(scores[~np.isnan(scores)], y[~np.isnan(scores)]), "scores": scores}


# ---------------------------------------------------------------- streaming over stored activations


def _resolve(p: str) -> Path:
    q = Path(p)
    if q.is_dir():
        return q
    r = runs_dir() / p
    if r.is_dir():
        return r
    raise SystemExit(f"no activations directory {p} (also tried {r})")


def load_rows(acts_dirs: list[Path]) -> tuple[list[dict], dict]:
    from acts.store import read_index

    rows, metas = [], []
    for d in acts_dirs:
        meta = json.loads((d / "meta.json").read_text())
        metas.append(meta)
        for r in read_index(d):
            rows.append({**r, "_dir": str(d)})
    m0 = metas[0]
    for m in metas[1:]:
        if (m["layers"], m["poolings"], m["hidden"]) != (m0["layers"], m0["poolings"], m0["hidden"]):
            raise SystemExit("activation dirs differ in layers/poolings/hidden size")
    return rows, m0


def label_rows(rows: list[dict], a) -> tuple[list[dict], np.ndarray, str]:
    """Attach labels; drop unlabelled or filtered passages. Returns (rows, y, description)."""
    if a.only_channels:
        keep = set(a.only_channels.split(","))
        rows = [r for r in rows if r["channel"] in keep]
    if a.exact_only:
        rows = [r for r in rows if r.get("exact", True)]
    if a.min_tokens:
        rows = [r for r in rows if r["n_tokens"] >= a.min_tokens]

    if a.channels:
        pos, neg = a.channels.split(",")
        rows = [r for r in rows if r["channel"] in (pos, neg)]
        return rows, np.array([r["channel"] == pos for r in rows]), f"channel {pos} (+) vs {neg} (-)"
    if a.labels:
        lab = {}
        for line in open(a.labels):
            j = json.loads(line)
            v = j.get(a.field)
            if v is not None:
                lab[j["passage_id"]] = bool(v)
        rows = [r for r in rows if r["passage_id"] in lab]
        return rows, np.array([lab[r["passage_id"]] for r in rows]), f"{a.labels}:{a.field}"
    if a.rollout_field:
        lab = {}
        for d in {r["_dir"] for r in rows}:
            f = Path(d).parent.parent / "rollouts.jsonl"  # <run>/acts/<name> -> <run>/rollouts.jsonl
            if not f.exists():
                raise SystemExit(f"{f} missing: run acts/passages.py on the run first")
            for line in open(f):
                j = json.loads(line)
                if j.get(a.rollout_field) is not None:
                    lab[j["sample_uuid"]] = bool(j[a.rollout_field])
        rows = [r for r in rows if r["sample_uuid"] in lab]
        return rows, np.array([lab[r["sample_uuid"]] for r in rows]), f"rollout {a.rollout_field}"
    raise SystemExit("give one of --channels, --labels/--field, --rollout-field")


def _iter_files(rows: list[dict]):
    """(dir, file, [(position in rows, row in file)]) per activation file, each file once."""
    by: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i, r in enumerate(rows):
        by.setdefault((r["_dir"], r["file"]), []).append((i, r["row"]))
    for (d, f), items in by.items():
        yield Path(d), f, items


def _read(d: Path, f: str):
    from safetensors import safe_open

    with safe_open(str(d / f), framework="np") as h:
        return h.get_tensor("acts")  # float16 [P, L, n_pool, H]


def sweep(rows: list[dict], y: np.ndarray, meta: dict, k: int, seed: int) -> dict:
    """Grouped k-fold DoM at every (layer, pooling), streaming each activation file twice."""
    L, P, H = len(meta["layers"]), len(meta["poolings"]), meta["hidden"]
    groups = [r["sample_uuid"] for r in rows]
    fmap = assign_folds(groups, y, k, seed)
    fold = np.array([fmap[g] for g in groups])

    # pass 1: class sums per fold -> train means for each fold, and all-data means
    S = np.zeros((k, 2, L, P, H), dtype=np.float64)
    N = np.zeros((k, 2), dtype=np.int64)
    for d, f, items in _iter_files(rows):
        A = _read(d, f)
        for i, j in items:
            c = int(y[i])
            S[fold[i], c] += A[j]
            N[fold[i], c] += 1
    tot_S, tot_N = S.sum(0), N.sum(0)
    means_all = tot_S / np.maximum(tot_N, 1)[:, None, None, None]
    W = np.zeros((k, L, P, H))
    valid = np.zeros(k, dtype=bool)
    for f in range(k):
        n_tr = tot_N - N[f]
        if (n_tr == 0).any() or N[f].sum() == 0:
            continue
        mu = (tot_S - S[f]) / n_tr[:, None, None, None]
        d = mu[1] - mu[0]
        W[f] = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-12)
        valid[f] = True
    d_all = means_all[1] - means_all[0]
    W_all = d_all / (np.linalg.norm(d_all, axis=-1, keepdims=True) + 1e-12)

    # pass 2: held-out scores
    scores = np.full((len(rows), L, P), np.nan, dtype=np.float32)
    for d, f, items in _iter_files(rows):
        A = _read(d, f).astype(np.float32)
        for i, j in items:
            if valid[fold[i]]:
                scores[i] = np.einsum("lph,lph->lp", A[j], W[fold[i]])

    res = {}
    for li, layer in enumerate(meta["layers"]):
        for pi, pool in enumerate(meta["poolings"]):
            per = []
            for f in range(k):
                m = (fold == f) & valid[f]
                per.append(auroc(scores[m, li, pi], y[m]) if m.any() else float("nan"))
            ok = [a for a in per if not np.isnan(a)]
            sv = scores[:, li, pi]
            has = ~np.isnan(sv)
            res[f"{layer}/{pool}"] = {"layer": layer, "pooling": pool,
                                      "auroc_mean": float(np.mean(ok)) if ok else float("nan"),
                                      "auroc_std": float(np.std(ok)) if ok else float("nan"),
                                      "auroc_folds": per, "auroc_pooled": auroc(sv[has], y[has])}
    return {"results": res, "scores": scores, "W_all": W_all, "means_all": means_all, "fold": fold,
            "n_by_class": tot_N.tolist()}


# ---------------------------------------------------------------- CLI


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="cross-validated DoM AUROC at every layer and pooling")
    s.add_argument("acts_dirs", nargs="+", help="<run>/acts/<name> dirs (absolute or relative to runs_dir())")
    g = s.add_argument_group("labels (pick one)")
    g.add_argument("--channels", help="POS,NEG channels, e.g. reasoning,tool_call (plumbing check)")
    g.add_argument("--labels", help="JSONL with passage_id and a label field")
    g.add_argument("--field", default="label")
    g.add_argument("--rollout-field", help="label every passage with its rollout's field from rollouts.jsonl")
    s.add_argument("--only-channels", help="restrict to these channels, comma-separated")
    s.add_argument("--exact-only", action="store_true")
    s.add_argument("--min-tokens", type=int, default=0)
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--name", default=None, help="output subdirectory (default derived from the labels)")
    a = ap.parse_args()

    t0 = time.time()
    dirs = [_resolve(p) for p in a.acts_dirs]
    rows, meta = load_rows(dirs)
    rows, y, desc = label_rows(rows, a)
    n_roll = len({r["sample_uuid"] for r in rows})
    if y.all() or (~y).all() or n_roll < a.folds:
        raise SystemExit(f"need both classes and >= {a.folds} rollouts; have {int(y.sum())} pos / "
                         f"{int((~y).sum())} neg in {n_roll} rollouts")
    print(f"[probes] {desc}: {int(y.sum())} positive / {int((~y).sum())} negative passages from {n_roll} rollouts; "
          f"{len(meta['layers'])} layers x {meta['poolings']}; {a.folds}-fold CV grouped by rollout", flush=True)

    out = sweep(rows, y, meta, a.folds, a.seed)
    res = out["results"]

    name = a.name or (f"channels-{a.channels.replace(',', '-vs-')}" if a.channels else
                      f"labels-{Path(a.labels).stem}-{a.field}" if a.labels else f"rollout-{a.rollout_field}")
    if a.only_channels:
        name += f"__only-{a.only_channels.replace(',', '+')}"
    od = dirs[0] / "probes" / name
    od.mkdir(parents=True, exist_ok=True)
    best = max(res.values(), key=lambda r: -1 if np.isnan(r["auroc_mean"]) else r["auroc_mean"])
    summary = {"labels": desc, "acts_dirs": [str(d) for d in dirs], "n_pos": int(y.sum()), "n_neg": int((~y).sum()),
               "n_rollouts": n_roll, "folds": a.folds, "seed": a.seed,
               "filters": {"only_channels": a.only_channels, "exact_only": a.exact_only, "min_tokens": a.min_tokens},
               "best": best, "results": res, "wall_s": time.time() - t0}
    (od / "results.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(od / "directions.npz", directions=out["W_all"].astype(np.float32),
                        mean_neg=out["means_all"][0].astype(np.float32),
                        mean_pos=out["means_all"][1].astype(np.float32),
                        layers=np.array(meta["layers"]), poolings=np.array(meta["poolings"]))
    np.savez_compressed(od / "cv_scores.npz", scores=out["scores"], y=y, fold=out["fold"],
                        passage_ids=np.array([r["passage_id"] for r in rows]),
                        layers=np.array(meta["layers"]), poolings=np.array(meta["poolings"]))

    pools = meta["poolings"]
    print(f"\n{'layer':>5}  " + "  ".join(f"{p + ' AUROC':>18}" for p in pools))
    for layer in meta["layers"]:
        cells = []
        for p in pools:
            r = res[f"{layer}/{p}"]
            cells.append(f"{r['auroc_mean']:.3f} +/- {r['auroc_std']:.3f}".rjust(18))
        print(f"{layer:>5}  " + "  ".join(cells))
    print(f"\nbest: layer {best['layer']} {best['pooling']}: AUROC {best['auroc_mean']:.4f} +/- {best['auroc_std']:.4f} "
          f"(pooled {best['auroc_pooled']:.4f}); wrote {od} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    if main():
        sys.exit(1)
