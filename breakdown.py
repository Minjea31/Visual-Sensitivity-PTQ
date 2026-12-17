"""Separate pairwise answer bias from image-dependent response, offline only."""

from pathlib import Path
import numpy as np
import json

root = Path("results")


def split(dataset, method):
    def get(tag):
        return np.load(root / f"{dataset}_{tag}.npz")["score"].astype(float)

    ids = np.load(root / f"{dataset}_{method}_metrics.npz")["idx"]
    ref = get("fp16")[ids]
    act = get(method)[ids]

    def components(s):
        return (s[0] + s[1]) / 2, (s[0] - s[1]) / 2

    def match(offset, contrast):
        return ((offset + contrast) >= 0) & ((offset - contrast) < 0)

    u, v = components(ref)
    a, b = components(act)
    du = (a - u) ** 2
    dv = (b - v) ** 2
    np.testing.assert_allclose(du + dv, ((ref - act) ** 2).mean(0), atol=1e-10)
    ok = match(u, v)
    q = match(a, b)
    common = match(u, b)
    vision = match(a, v)
    lost = ok & ~q
    observed = dict(
        pairs=len(u),
        original=int(ok.sum()),
        both=int(q.sum()),
        lost=int(lost.sum()),
        gained=int((q & ~ok).sum()),
        common_fraction=du.sum() / (du + dv).sum(),
        shift=np.mean(a - u),
        gap_change=np.mean(2 * (b - v)),
        restore_center=int(common.sum()),
        restore_contrast=int(vision.sum()),
        loss_rescued_by_center=int((lost & common).sum()),
        loss_rescued_by_contrast=int((lost & vision).sum()),
        negative_order=int((b <= 0).sum()),
    )
    return observed


if __name__ == "__main__":
    report = {}
    for file in root.glob("*_summary.json"):
        name = file.name[:-13]
        for rec in json.loads(file.read_text())[1:]:
            tag = rec["tag"]
            report[name + "_" + tag] = split(name, tag)
    print(json.dumps(report, indent=1))
    (root / "breakdown.json").write_text(json.dumps(report, indent=2))
