"""Paired evaluation. GPU tensors stay out of the analysis."""

import json
import sys
from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

torch.set_num_threads(3)
root = Path("results")


def readjson(f):
    return json.loads((root / f).read_text())


def pair_indices(rows, dataset, control=False):
    if "vqa" in dataset:
        pairs = np.arange(len(rows)).reshape(-1, 2)
        assert len({r["image"] for r in rows}) == len(rows) and (
            dataset != "vqa" or len(rows) == 1000
        )
    else:
        d = defaultdict(lambda: [[], []])
        for i, r in enumerate(rows):
            d[r["text"]][int(r["label"] == "no")].append(i)
        pairs = []
        rng = np.random.default_rng(451)
        for key, (yes, no) in sorted(d.items()):
            rng.shuffle(yes)
            rng.shuffle(no)
            if control:
                for ids in [yes, no]:
                    pairs.extend(zip(ids[::2], ids[1::2]))
            else:
                pairs.extend(zip(yes, no))
        pairs = np.array(pairs)
    for a, b in pairs:
        assert (
            rows[a]["image"] != rows[b]["image"] and rows[a]["text"] == rows[b]["text"]
        )
        assert (rows[a]["label"] == rows[b]["label"]) == control
        if not control:
            assert rows[a]["label"] == "yes"
    return pairs.T


def metrics(x, y, ids):
    parts = []
    for a, b in zip(*[np.array_split(i, min(len(i), 16)) for i in ids]):
        p, q = x[a].float(), x[b].float()
        u, v = y[a].float(), y[b].float()
        d = p - q
        t = u - v
        dp = d.square().sum(-1)
        dt = t.square().sum(-1)
        mse = ((p - u).square().mean(-1) + (q - v).square().mean(-1)) / 2
        e = (d - t).square().sum(-1) / dp.clamp_min(1e-10)
        r = (dt / dp.clamp_min(1e-10)).sqrt()
        sim = (d * t).sum(-1) / (dp * dt).sqrt().clamp_min(1e-10)
        parts.append(torch.stack([r, sim, e, mse, dp], -1).numpy())
    z = np.concatenate(parts)
    assert np.isfinite(z).all()
    return z


def prediction(rows, ids, fp, y, z):
    # Predict either member changing its forced choice without using quantized logits as features.
    target = ((fp[ids] >= 0) != (y[ids] >= 0)).any(0)
    if min(target.sum(), (~target).sum()) < 10:
        return None
    group = [rows[i]["text"] for i in ids[0]]
    m = z[:, :17, 2, :].mean(1)
    margin = np.sort(abs(fp[ids]), axis=0).T
    ordinary = np.log(m[:, 3] + 1e-10)
    change = np.log(m[:, 2] + 1e-10)
    out = []
    for xx in [
        ordinary[:, None],
        change[:, None],
        np.c_[margin, ordinary],
        np.c_[margin, ordinary, change],
    ]:
        pred = np.empty(len(group))
        for train, test in GroupKFold(5).split(xx, target, group):
            if len(set(target[train])) < 2:
                return None
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            pred[test] = model.fit(xx[train], target[train]).predict_proba(xx[test])[
                :, 1
            ]
        out.append(pred)
    auc = [roc_auc_score(target, s) for s in out]
    return dict(
        changes=int(target.sum()), mse=auc[0], diff=auc[1], base=auc[2], extended=auc[3]
    )


def summarize(dataset, tags):
    rows = readjson(dataset + "_rows.json")
    target = np.array([r["label"] == "yes" for r in rows])
    ids = pair_indices(rows, dataset)
    a, b = ids
    if "vqa" not in dataset:
        ctrl = pair_indices(rows, dataset, True)

    def prefix(tag):
        return dataset + "_" + tag

    def get(tag):
        return np.load(root / (prefix(tag) + ".npz"))

    teacher = get("fp16")
    fp = teacher["score"]
    x = torch.load(".cache/" + prefix("fp16") + ".pt")
    assert x.shape == (len(rows), 22, 3, 2048)
    table = []
    correct = (fp >= 0) == target
    rng = np.random.default_rng(982)
    if "vqa" in dataset:
        samples = rng.integers(0, len(a), (10000, len(a)))
    for tag in tags:
        obs = get(tag)
        f = obs["score"]
        right = (f >= 0) == target
        mask = correct[a] & correct[b]
        both = right[a] & right[b]
        rec = dict(
            tag=tag,
            items=len(rows),
            pairs=len(a),
            accuracy=right.mean(),
            pair_acc=both.mean(),
            flips=int((right != correct).sum()),
            lost=int((correct & ~right).sum()),
            gained=int((~correct & right).sum()),
            pair_lost=int((mask & ~both).sum()),
            pair_gained=int((~mask & both).sum()),
            order=float((f[a] > f[b]).mean()),
            yes_rate=float((f >= 0).mean()),
            mean_gap=float((f[a] - f[b]).mean()),
            attention=float(obs["attention"].mean()),
        )
        if "vqa" in dataset:
            for key, values in [
                ("acc", (right.astype(float) - correct)[ids].mean(0)),
                ("pair", both.astype(float) - mask),
            ]:
                rec[key + "_ci"] = np.percentile(
                    values[samples].mean(1) * 100, [2.5, 97.5]
                ).tolist()
        if tag != "fp16":
            y = torch.load(".cache/" + prefix(tag) + ".pt")
            z = metrics(x, y, ids)
            np.savez_compressed(
                root / (prefix(tag) + "_metrics.npz"), idx=ids, metrics=z
            )
            rec["auc"] = prediction(rows, ids, fp, f, z)
            rec["ratio"], rec["cos"], rec["error"] = map(
                float, np.median(z[:, -1, 2, :3], 0)
            )
            rec["attention_absdiff"] = float(
                abs(obs["attention"] - teacher["attention"]).mean()
            )
            if "vqa" not in dataset:
                control = metrics(x, y, ctrl)
                rec["same_answer"] = np.median(control[:, -1, 2, :3], 0).tolist()
                rec["same_n"] = int(ctrl.shape[1])
            rec["peak_increment_layer"] = int(
                np.diff(np.r_[0, np.median(z[:, :, 2, 2], 0)]).argmax()
            )
            del y
        table.append(rec)
        print(
            dataset,
            tag,
            round(rec["accuracy"], 4),
            round(rec["pair_acc"], 4),
            rec.get("cos"),
            rec.get("auc"),
            flush=True,
        )
    (root / (dataset + "_summary.json")).write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    summarize(sys.argv[1], sys.argv[2:])
