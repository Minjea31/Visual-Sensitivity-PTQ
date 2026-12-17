import json
import random
import zipfile
import concurrent.futures
import urllib.request
from pathlib import Path
from PIL import Image


def read(key):
    z = zipfile.ZipFile(next(Path(".cache").glob("v2_" + key + "*zip")))
    return json.load(z.open(z.namelist()[0]))


def main():
    questions = {x["question_id"]: x for x in read("Questions")["questions"]}
    ans = {
        a["question_id"]: a["multiple_choice_answer"]
        for a in read("Annotations")["annotations"]
        if a["answer_type"] == "yes/no"
        and sum(i["answer"] == a["multiple_choice_answer"] for i in a["answers"]) >= 8
    }
    pairs = read("Complementary")
    random.Random(873).shuffle(pairs)
    used = {
        int(f.stem.split("_")[-1])
        for f in (Path.home() / "TinyLLaVA-PruneQuant/data/eval/pope/val2014").glob(
            "*.jpg"
        )
    }
    dest = Path(".cache/vqa")
    dest.mkdir(exist_ok=True)
    rows = []
    for a, b in pairs:
        if {ans.get(a), ans.get(b)} != {"yes", "no"}:
            continue
        if ans[a] == "no":
            a, b = b, a
        x, y = questions[a], questions[b]
        if x["question"] != y["question"] or {x["image_id"], y["image_id"]} & used:
            continue
        used.update([x["image_id"], y["image_id"]])
        rows.append(
            [
                dict(
                    image="COCO_val2014_%012d.jpg" % q["image_id"],
                    text=q["question"],
                    label=ans[q["question_id"]],
                    question_id=q["question_id"],
                )
                for q in (x, y)
            ]
        )
        if len(rows) == 500:
            break
    assert len(rows) == 500
    print("pairs", len(rows), flush=True)
    Path("results/vqa.json").write_text(json.dumps(rows))

    def get(row):
        path = dest / row["image"]
        for _ in range(3):
            try:
                if not path.exists():
                    data = urllib.request.urlopen(
                        "https://s3.amazonaws.com/images.cocodataset.org/val2014/"
                        + path.name,
                        timeout=20,
                    ).read()
                    path.write_bytes(data)
                with Image.open(path) as im:
                    im.verify()
                return 1
            except Exception:
                path.unlink(missing_ok=True)
        print("error", path)
        return 0

    with concurrent.futures.ThreadPoolExecutor(14) as pool:
        for i, ok in enumerate(pool.map(get, [r for pair in rows for r in pair])):
            if not ok:
                raise OSError("VQA image download failed. Retry pairs.py.")
            if i % 100 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
