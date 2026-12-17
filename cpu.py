"""CPU validation with FP32 activations and FP16-rounded weights."""

import torch
import sys
import time
import json
from pathlib import Path
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer
from safetensors import safe_open
from runtime import official_imports
import run
from rptq.extra_ptq import signed
from rptq.evaluation import linear_weights, set_weight
import numpy as np

official_imports()
torch.set_num_threads(8)


def model():
    folder = Path.home() / "TinyLLaVA-PruneQuant/model/TinyLLaVA-1.5B"
    config = LlamaConfig.from_dict(json.loads((folder / "config.json").read_text()))
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        m = LlamaForCausalLM(config).eval()
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    files = {f: safe_open(folder / f, framework="pt") for f in set(index.values())}
    m.load_state_dict(
        {k: files[index[k]].get_tensor(k).half().float() for k in m.state_dict()},
        assign=True,
    )
    for block in m.model.layers:
        block.self_attn.rotary_emb = type(block.self_attn.rotary_emb)(
            64, 2048, 10000.0, device="cpu"
        )
    run.tok = LlamaTokenizer.from_pretrained(folder)
    run.tokens = [run.tok.encode(t, add_special_tokens=False)[0] for t in ["Yes", "No"]]
    run.m = m
    return m


@torch.inference_mode()
def main():
    data, count, *methods = sys.argv[1:]
    count = int(count)
    tag = "cpu" + data + str(count)
    if data == "pope":
        rows = run.pope()[1][:count]
        cache = torch.load(".cache/pope.pt")
    else:
        rows = [
            [r] for pair in json.load(open("results/vqa.json"))[:count] for r in pair
        ]
        cache = torch.load(f".cache/sub{count}.pt")
    Path("results/" + tag + "_rows.json").write_text(json.dumps(sum(rows, [])))
    m = model()
    orig = [
        {k: w.half() for k, w in linear_weights(block).items()}
        for block in m.model.layers
    ]
    for method in methods:
        start = time.time()
        for block, params in zip(m.model.layers, orig):
            for k, w in params.items():
                set_weight(
                    block,
                    k,
                    (
                        w if method == "fp16" else signed(w, int(method[-1])).weight()
                    ).float(),
                )
        print(method, "ready", time.time() - start)
        out = []
        for i in range(0, len(rows), 2):
            out.append(run.evaluate(rows[i : i + 2], cache, i == 0))
            print(method, i, round(time.time() - start, 2), flush=True)
        x, att, score = [torch.cat(z) for z in zip(*out)]
        assert torch.isfinite(x).all() and torch.isfinite(score).all()
        torch.save(x, f".cache/{tag}_{method}.pt")
        np.savez(
            f"results/{tag}_{method}.npz", attention=att.numpy(), score=score.numpy()
        )


if __name__ == "__main__":
    main()
