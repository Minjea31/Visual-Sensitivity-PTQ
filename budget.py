"""Constant intercept fitted on small image budgets in the same five held-out folds."""

import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold

p = Path("results")


def simulate():
    rows = json.loads((p / "pope_rows.json").read_text())
    group = np.array([r["image"] for r in rows])
    y = np.array([r["label"] == "yes" for r in rows])
    fp, q = [
        np.load(p / f"pope_{tag}.npz")["score"].astype(float)
        for tag in ("fp16", "rtn4")
    ]
    sizes = [1, 4, 16, 32, 64, 128]
    trials = 200
    offsets = np.empty((len(sizes), trials, len(rows)))
    rng = np.random.default_rng(844)
    for train, test in GroupKFold(5).split(q, y, group):
        images = np.unique(group[train])
        assert not set(images) & set(group[test])
        residual = np.array([(fp - q)[group == image].mean() for image in images])
        sample = np.stack([rng.permutation(residual) for _ in range(trials)])
        for j, n in enumerate(sizes):
            offsets[j][:, test] = sample[:, :n].mean(1, keepdims=True)
    result = []
    for n, shift in zip(sizes, offsets):
        est = q + shift
        delta = (((est >= 0) == y).mean(1) - ((q >= 0) == y).mean()) * 100
        mse = ((fp - est) ** 2).mean(1)
        result.append(
            dict(
                images=n,
                draws=trials,
                delta_pp_mean=delta.mean(),
                delta_pp_p05_p95=np.percentile(delta, [5, 95]).tolist(),
                mse_mean=mse.mean(),
                mse_reduction_pct=100 * (1 - mse.mean() / np.mean((fp - q) ** 2)),
            )
        )
    print(result)
    (p / "budget.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    simulate()
