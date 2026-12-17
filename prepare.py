"""Prepare pinned model and random POPE inputs, preserving existing local files."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from PIL import Image
from huggingface_hub import snapshot_download

BASE = Path.home() / "TinyLLaVA-PruneQuant"
POPE = BASE / "data/eval/pope"
REV = "08d957b917e5a378a2f99d35b6293c536a66298b"
MODELS = {
    "TinyLLaVA-1.5B": "e1fe174363732086223af5ca9dab6f4309f66278",
    "TinyLLaVA-1.5B-SigLIP": "0a95c431e2c8636d003f5db08adf9ea7dc3b6081",
}


def image(name):
    path = POPE / "val2014" / name
    if not path.exists():
        url = "https://s3.amazonaws.com/images.cocodataset.org/val2014/" + name
        with urlopen(url, timeout=60) as response:
            temp = path.with_suffix(".part")
            temp.write_bytes(response.read())
        with Image.open(temp) as im:
            im.verify()
        temp.replace(path)
    with Image.open(path) as im:
        im.verify()


def prepare_pope():
    (POPE / "val2014").mkdir(parents=True, exist_ok=True)
    file = POPE / "questions.jsonl"
    if not file.exists():
        url = f"https://raw.githubusercontent.com/RUCAIBox/POPE/{REV}/output/coco/coco_pope_random.json"
        with urlopen(url, timeout=60) as response:
            records = [json.loads(line) for line in response if line.strip()]
        for row in records:
            row["category"] = "random"
            row["question_id"] = "random_" + str(row["question_id"])
        file.write_text("".join(json.dumps(r) + "\n" for r in records))
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    images = {r["image"] for r in rows if r["category"] == "random"}
    assert len(images) == 500 and all(
        Path(i).name == i and i.endswith(".jpg") for i in images
    )
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(image, sorted(images)))


if __name__ == "__main__":
    for model, revision in MODELS.items():
        dest = BASE / "model" / model
        if dest.exists():
            print("Retaining existing local model", dest)
        else:
            snapshot_download(
                "bczhou/" + model,
                revision=revision,
                local_dir=dest,
                allow_patterns=["*.json", "*.safetensors", "tokenizer.model", "*.bin"],
            )
    prepare_pope()
