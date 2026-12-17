from pathlib import Path
import torch
import sys
from runtime import load, batch_inputs

root = Path.home() / "TinyLLaVA-PruneQuant/data/eval/pope"


@torch.inference_mode()
def cache(name):
    if name == "pope":
        paths = sorted((root / "val2014").glob("*.jpg"))
    else:
        paths = sorted(Path(".cache/vqa").glob("*.jpg"))
    tok, m, p, _ = load()
    print(
        "loaded",
        len(paths),
        type(m.model.layers[0].self_attn),
        m.model.layers[0].self_attn,
    )
    results = {}
    for i in range(0, len(paths), 8):
        group = paths[i : i + 8]
        ids, pix, mask, _ = batch_inputs(
            tok, m, p, group, ["Is there a dog in the image?"] * len(group)
        )
        xx = m.get_vision_tower()(pix)
        proj = m.model.mm_projector(xx)
        if i == 0:
            m.config.tokenizer_padding_side = "left"
            ref = m.prepare_inputs_labels_for_multimodal(
                ids, None, mask, None, None, pix
            )[4]
            j = int((ids[0] == -200).nonzero()[0])
            assert torch.equal(ref[:, j : j + 729], proj)
            print(ids[0].tolist(), tok.decode(ids[0, j + 1 :]), j, proj.shape)
        for path, v in zip(group, proj.cpu()):
            results[path.name] = v.clone()
        if i % 80 == 0:
            print(i)
    assert results
    torch.save(results, f".cache/{name}.pt")


if __name__ == "__main__":
    cache(sys.argv[1])
