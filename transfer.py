"""Test frozen POPE offsets on an independent dataset under the same CPU protocol."""

import numpy as np
import json
from pathlib import Path

p = Path("results")


def values(name, tag):
    return np.load(p / f"{name}_{tag}.npz")["score"].astype(float)


def evaluate(source="cpupope32", target="cpuvqa12"):
    rows, test = [
        json.loads((p / f"{name}_rows.json").read_text()) for name in (source, target)
    ]
    assert not {r["image"] for r in rows} & {r["image"] for r in test}
    fp = values(target, "fp16")
    y = np.array([r["label"] == "yes" for r in test])

    def stats(s):
        ok = (s >= 0) == y
        return dict(
            correct=int(ok.sum()),
            pairs=int(ok.reshape(-1, 2).all(1).sum()),
            mse=float(np.mean((s - fp) ** 2)),
            flips=int(((s >= 0) != (fp >= 0)).sum()),
        )

    out = {}
    for tag in ["rtn4", "rtn3"]:
        shift = float(np.mean(values(source, "fp16") - values(source, tag)))
        raw = values(target, tag)
        out[tag] = dict(shift=shift, raw=stats(raw), adjusted=stats(raw + shift))
    print(out)
    (p / f"{target}_transfer.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    evaluate()
