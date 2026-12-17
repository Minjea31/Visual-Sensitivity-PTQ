from pathlib import Path
import json
import sys
import time
import torch
from runtime import load, batch_inputs


@torch.inference_mode()
def main(n):
    torch.set_num_threads(6)
    t = time.time()
    tok, m, proc, _ = load(device="cpu")
    tower = m.get_vision_tower().float()
    adapter = m.model.mm_projector.float()
    rows = [r for pair in json.load(open("results/vqa.json"))[:n] for r in pair]
    feats = {}
    for i in range(0, len(rows), 2):
        subset = rows[i : i + 2]
        paths = [Path(".cache/vqa") / r["image"] for r in subset]
        _, pixels, _, _ = batch_inputs(
            tok, m, proc, paths, [r["text"] for r in subset], device="cpu"
        )
        v = adapter(tower(pixels.float())).half()
        for r, x in zip(subset, v):
            feats[r["image"]] = x.clone()
        print(i, round(time.time() - t, 2))
    torch.save(feats, f".cache/sub{n}.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]))
