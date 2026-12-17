"""Post-hoc diagnostic on POPE with image-disjoint held-out predictions."""

import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold


def compute():
    root = Path("results")
    rows = json.loads((root / "pope_rows.json").read_text())
    y = np.array([r["label"] == "yes" for r in rows])
    image = np.array([r["image"] for r in rows])

    def get(tag):
        return np.load(root / f"pope_{tag}.npz")["score"].astype(float)

    fp = get("fp16")
    out = {}
    for tag in ["rtn8", "rtn4", "rtn3"]:
        if not (root / f"pope_{tag}.npz").is_file():
            continue
        score = get(tag)
        corrected = np.zeros_like(score)
        offsets = []
        # One fitted intercept per fold. Targets are teacher logits, never gold labels.
        for train, test in GroupKFold(5).split(score, y, image):
            assert not set(image[train]) & set(image[test])
            shift = np.mean(fp[train] - score[train])
            offsets.append(shift)
            corrected[test] = score[test] + shift

        def by_image(x):
            return np.array([x[image == key].mean() for key in np.unique(image)])

        perfect = (fp >= 0) == y

        def result(s):
            ok = (s >= 0) == y
            return dict(
                correct=int(ok.sum()),
                accuracy=ok.mean(),
                lost=int((perfect & ~ok).sum()),
                gained=int((~perfect & ok).sum()),
                mse=np.mean((fp - s) ** 2),
                yes_rate=(s >= 0).mean(),
                flips=int(np.sum(ok != perfect)),
            )

        base = result(score)
        new = result(corrected)
        d = by_image(((corrected >= 0) == y).astype(int) - ((score >= 0) == y))
        ci = np.percentile(
            np.random.default_rng(412).choice(d, (10000, len(d))).mean(1) * 100,
            [2.5, 97.5],
        )
        delta = by_image(((score >= 0) == y).astype(int) - perfect)
        raw_ci = np.percentile(
            np.random.default_rng(412).choice(delta, (10000, len(delta))).mean(1) * 100,
            [2.5, 97.5],
        )
        out[tag] = dict(
            raw_vs_fp16_ci_pp=raw_ci.tolist(),
            raw=base,
            corrected=new,
            offsets=offsets,
            delta_ci_pp=ci.tolist(),
        )
    (root / "offset.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(compute())
