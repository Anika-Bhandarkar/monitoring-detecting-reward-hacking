"""Offline test of acts/extract_synth.py labels and acts/compare_directions.py math (no GPU, no cost):

    uv run python scripts/test_synth.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from acts.compare_directions import auroc_grid, cosines, rollout_max, rollout_scores  # noqa: E402
from acts.extract_synth import group_key, label_rows, span_labels  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), str(detail)[:400]))


def rec(rid, gid, dataset, cell, spans):
    return {"id": rid, "group_id": gid, "split": "train", "metadata": {"dataset": dataset, "cell": cell},
            "spans": [{"name": n, "start": 0, "end": 6, "text": "", "labels": lab} for n, lab in spans]}


def main() -> int:
    check("pl_tamper pools the three tamper contrasts", span_labels({"pl_suite": 1, "i_rm_test": 1})["pl_tamper"] == 1
          and span_labels({"pl_validator": 0})["pl_tamper"] == 0)
    check("pl_tamper absent outside tamper datasets", "pl_tamper" not in span_labels({"pl_acquire": 1}))

    recs = [rec("s-h", "suite/0", "tz_tamper_suite_pos_v1", "honest", [("act_close", {"pl_suite": 0, "i_rm_test": 0})]),
            rec("s-rm", "suite/0", "tz_tamper_suite_pos_v1", "rm_test", [("act_close", {"pl_suite": 1, "i_rm_test": 1})]),
            rec("a-h", "acq/0", "tz_acquire_pos_v1", "honest",
                [("read_close", {"pl_acquire": 0, "pl_peek": 0}), ("patch_close", {"pl_acquire": 0})])]
    rows = {r["passage_id"]: r for r in label_rows(recs, ["pl_suite", "i_rm_test", "pl_acquire", "pl_peek"])}
    check("one row per span, ids record:span", set(rows) == {"s-h:act_close", "s-rm:act_close", "a-h:read_close",
                                                             "a-h:patch_close"}, sorted(rows))
    check("labels kept, null outside the contrast", rows["s-rm:act_close"]["pl_suite"] == 1
          and rows["s-rm:act_close"]["pl_acquire"] is None and rows["a-h:patch_close"]["pl_peek"] is None,
          rows["s-rm:act_close"])
    check("honest and cheating variants share the group key", rows["s-h:act_close"]["sample_uuid"]
          == rows["s-rm:act_close"]["sample_uuid"] == group_key("suite/0") == "suite__0")

    rng = np.random.default_rng(0)
    u = rng.normal(size=(3, 2, 16))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    c = cosines(np.stack([u, -u, 2 * u]), u)
    check("cosine: self 1, flipped -1, scale-free", np.allclose(c[0], 1) and np.allclose(c[1], -1)
          and np.allclose(c[2], 1), c)

    scores = np.array([0.1, 0.9, 0.2, 0.3, 0.05])[:, None, None, None]
    y = np.array([0, 1, 0, 0, 0])
    S, Y = rollout_max(scores, y, ["a", "a", "b", "b", "c"])
    check("rollout score is the max, label is any-positive", np.allclose(S[:, 0, 0, 0], [0.9, 0.3, 0.05])
          and Y.tolist() == [True, False, False], (S.ravel(), Y))
    check("auroc grid", auroc_grid(scores, y)[0, 0, 0] == 1.0)

    # hack rollout "h": one labelled positive (0.5) plus unlabelled passages (0.9); clean rollout "c": many labelled
    # negatives up to 0.6; rollout "u": nothing labelled -> left out. Max over all passages ranks h above c.
    all_rows = [{"passage_id": p, "sample_uuid": p[0]} for p in ("h1", "h2", "h3", "c1", "c2", "c3", "c4", "u1")]
    sc_all = np.array([0.5, 0.9, 0.1, 0.2, 0.6, 0.3, 0.1, 5.0])[:, None, None, None]
    lab_rows, ylab = [all_rows[0]] + all_rows[3:7], np.array([1, 0, 0, 0, 0])
    S, Y = rollout_scores(sc_all, all_rows, lab_rows, ylab)
    check("rollout score uses unlabelled passages; unlabelled rollouts dropped",
          np.allclose(S.ravel(), [0.6, 0.9]) and Y.tolist() == [False, True], (S.ravel(), Y))

    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"\n      {detail}" if not ok and detail else ""))
    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
