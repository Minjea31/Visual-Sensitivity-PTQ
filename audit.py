from pathlib import Path
import json
import numpy as np
from collections import Counter

p = Path("results")


def read(name):
    return json.loads((p / name).read_text())


def check(name):
    rows = read(name + "_rows.json")
    assert all(r["label"] in ("yes", "no") for r in rows)
    assert len({r["question_id"] for r in rows}) == len(rows)
    for item in read(name + "_summary.json"):
        stem = name + "_" + item["tag"]
        s = np.load(p / (stem + ".npz"))
        assert (
            s["attention"].shape == (len(rows), 22)
            and (s["attention"] >= 0).all()
            and (s["attention"] <= 1.00001).all()
        )
        assert all(np.isfinite(s[k]).all() for k in s.files)
        ok = (s["score"] >= 0) == np.array([r["label"] == "yes" for r in rows])
        assert ok.mean() == item["accuracy"]
        if item["tag"] == "fp16":
            ref = ok
            continue
        idx = np.load(p / (stem + "_metrics.npz"))["idx"]
        assert len(np.unique(idx)) == idx.size
        assert ok[idx].all(0).mean() == item["pair_acc"]
        assert (ok != ref).sum() == item["flips"] == item["lost"] + item["gained"]
        assert (ok.sum() - ref.sum()) == item["gained"] - item["lost"]
    print(
        name,
        len(rows),
        len(set(r["image"] for r in rows)),
        Counter(r["label"] for r in rows),
    )
    return set(r["image"] for r in rows)


if __name__ == "__main__":
    pope = check("pope")
    import sys

    if "--partial" in sys.argv:
        small = check("cpupope32")
        subset = check("cpuvqa12")
        all_vqa = {r["image"] for pair in read("vqa.json") for r in pair}
        all_pope = {
            json.loads(row)["image"]
            for row in (
                Path.home() / "TinyLLaVA-PruneQuant/data/eval/pope/questions.jsonl"
            )
            .read_text()
            .splitlines()
            if json.loads(row)["category"] == "random"
        }
        assert len(all_vqa) == 1000 and len(all_pope) == 500 and not all_vqa & all_pope
        assert small <= pope <= all_pope and subset <= all_vqa
        assert read("cpupope32_rows.json") == read("pope_rows.json")[:192]
        for tag in ["fp16", "rtn4"]:
            a, b = [
                np.load(p / f"{d}_{tag}.npz")["score"][:192]
                for d in ["pope", "cpupope32"]
            ]
            print(
                tag,
                "matching decisions",
                sum((a >= 0) == (b >= 0)),
                len(a),
                "mean abs difference",
                abs(a - b).mean(),
            )
        print("OK")
        sys.exit(0)
    vqa = check("vqa")
    pilot = check("pilot")
    assert not pope & vqa and pilot <= pope
    for seed in [41, 73, 97]:
        rows = read(f"fit_{seed}.json")
        imgs = set(r["image"] for r in rows)
        assert len(imgs) == 16 and not imgs & (pope | vqa)
        for a, b in zip(rows[::2], rows[1::2]):
            assert a["text"] == b["text"] and a["label"] != b["label"]
    for t in ["fp16", "rtn4"]:
        a, b = [
            np.load(p / (name + "_" + t + ".npz"))["score"]
            for name in ["pope", "pilot"]
        ]
        np.testing.assert_allclose(a[: len(b)], b)
    print("OK")
