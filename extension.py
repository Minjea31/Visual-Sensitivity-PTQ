"""Check the two primary methods on the POPE images outside the pilot."""

import json
import numpy as np
from compare import ROOT, SEEDS, read, scores, interval


def calculate():
    rows = read("extension_rows")
    assert rows == read("pope_rows")[576:] and len(rows) == 356 * 6
    assert not {r["image"] for r in rows} & {r["image"] for r in read("pilot_rows")}
    assert len({r["image"] for r in rows}) == 356
    assert all(
        len({r["image"] for r in rows[i : i + 6]}) == 1 for i in range(0, len(rows), 6)
    )
    y = np.array([r["label"] == "yes" for r in rows])
    teacher = scores("pope", "fp16")[576:]
    # Keep only originally matched pairs with both endpoints outside the pilot.
    with np.load(ROOT / "pope_rtn4_metrics.npz") as metrics:
        ids = metrics["idx"]
        a, b = ids[:, (ids >= 576).all(0)] - 576
    assert y[a].all() and not y[b].any()
    assert all(rows[i]["text"] == rows[j]["text"] for i, j in zip(a, b))
    summary = dict(images=356, items=len(y), pairs=len(a), seeds=list(SEEDS))
    values = {}
    for tag in ("gptq4", "paired4"):
        s = np.stack([scores("extension", f"{tag}_{k}") for k in SEEDS])
        ok = (s >= 0) == y
        e = s - teacher
        m, d = (e[:, a] + e[:, b]) / 2, (e[:, a] - e[:, b]) / 2
        np.testing.assert_allclose(m * m + d * d, (e[:, a] ** 2 + e[:, b] ** 2) / 2)
        values[tag] = dict(
            accuracy=100.0 * ok,
            score_mse=e**2,
            pair_accuracy=100.0 * (ok[:, a] & ok[:, b]),
            center_mse=m**2,
            contrast_mse=d**2,
        )
        summary[tag] = {k: v.mean(1).tolist() for k, v in values[tag].items()}
    paired, base = values["paired4"], values["gptq4"]
    summary["paired_minus_gptq4"] = {
        k: interval((paired[k] - base[k]).mean(0).reshape(-1, 6).mean(1))
        for k in ("accuracy", "score_mse")
    }
    return summary


if __name__ == "__main__":
    data = calculate()
    print(data)
    (ROOT / "extension_comparison.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
