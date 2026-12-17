"""Recompute the paired contrasts from saved scores. Requires only NumPy."""

import json
from pathlib import Path
import numpy as np

ROOT = Path("results")
SEEDS = (41, 73, 97)
ARMS = ("gptq4", "paired4", "shuffle4", "pooled4")


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def scores(dataset, method):
    with np.load(ROOT / f"{dataset}_{method}.npz", allow_pickle=False) as data:
        x = data["score"].astype(float)
    assert x.ndim == 1 and np.isfinite(x).all()
    return x


def interval(d):
    """Percentile bootstrap over independent sampling units, paired by construction."""
    units = np.asarray(d, dtype=float)
    assert units.ndim == 1 and len(units) > 1 and np.isfinite(units).all()
    rng = np.random.default_rng(923)
    draws = np.concatenate(
        [rng.choice(units, size=(500, len(units))).mean(1) for _ in range(20)]
    )
    return dict(
        mean=float(units.mean()), ci95=np.percentile(draws, [2.5, 97.5]).tolist()
    )


def labels(dataset):
    rows = read(dataset + "_rows")
    return np.array([r["label"] == "yes" for r in rows])


def pilot():
    rows = read("pilot_rows")
    assert len(rows) == 576 and len({r["image"] for r in rows}) == 96
    assert all(
        len({r["image"] for r in rows[i : i + 6]}) == 1 for i in range(0, len(rows), 6)
    )
    y = labels("pilot")
    base = scores("pilot", "fp16")
    with np.load(ROOT / "pilot_rtn4_metrics.npz") as src:
        a, b = src["idx"]
    assert y[a].all() and not y[b].any()
    assert all(rows[i]["text"] == rows[j]["text"] for i, j in zip(a, b))

    def compute(x):
        ok = (x >= 0) == y
        err = x - base
        center = ((err[:, a] + err[:, b]) / 2) ** 2
        contrast = ((err[:, a] - err[:, b]) / 2) ** 2
        np.testing.assert_allclose(
            center + contrast, (err[:, a] ** 2 + err[:, b] ** 2) / 2
        )
        return dict(
            accuracy=ok * 100.0,
            pair_accuracy=(ok[:, a] & ok[:, b]) * 100.0,
            score_mse=err**2,
            center_mse=center,
            contrast_mse=contrast,
        )

    arms = {
        k: compute(np.stack([scores("pilot", f"{k}_{s}") for s in SEEDS])) for k in ARMS
    }
    arms["rtn4"] = compute(np.tile(scores("pilot", "rtn4"), (3, 1)))
    result = {"seeds": SEEDS, "pairs": len(a), "methods": {}, "paired_minus": {}}
    for tag, arm in arms.items():
        result["methods"][tag] = {k: v.mean(1).tolist() for k, v in arm.items()}
        if tag == "paired4":
            continue
        delta = {k: arms["paired4"][k] - v for k, v in arm.items()}
        result["paired_minus"][tag] = {
            k: interval(delta[k].mean(0).reshape(-1, 6).mean(1))
            for k in ("accuracy", "score_mse")
        }
    return result


def cross_domain():
    fp = scores("vqa", "fp16")
    y = labels("vqa")
    assert len(y) == 1000 and y[::2].all() and not y[1::2].any()
    out = {}
    for tag in ("rtn8", "rtn4", "rtn3"):
        shift = float((scores("pope", "fp16") - scores("pope", tag)).mean())
        raw = scores("vqa", tag)
        adj = raw + shift
        ok, new = [((s >= 0) == y).reshape(-1, 2) for s in (raw, adj)]
        out[tag] = dict(
            shift=shift,
            correct=[int(ok.sum()), int(new.sum())],
            pairs=[int(ok.all(1).sum()), int(new.all(1).sum())],
            mse=[float(((s - fp) ** 2).mean()) for s in (raw, adj)],
            delta_acc_pp=interval((new.mean(1) - ok.mean(1)) * 100),
            delta_pair_pp=interval((new.all(1) * 1.0 - ok.all(1)) * 100),
            delta_mse=interval(
                ((adj - fp) ** 2 - (raw - fp) ** 2).reshape(-1, 2).mean(1)
            ),
        )
    return out


if __name__ == "__main__":
    for name, fn in [("pilot_comparison", pilot), ("gpu_transfer", cross_domain)]:
        data = fn()
        (ROOT / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        print(name, data.get("paired_minus", data))
