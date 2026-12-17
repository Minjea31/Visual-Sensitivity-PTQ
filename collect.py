import cpu
import run
import torch
import json
import time
from pathlib import Path

folder = Path(".cache/study")
seeds = [41, 73, 97]


@torch.inference_mode()
def main():
    m = cpu.model()
    cal, test = run.pope()
    cache = torch.load(".cache/pope.pt")
    plan = {seed: run.calibration_pairs(cal, seed) for seed in seeds}
    Path("study/fit.json").write_text(json.dumps(plan))
    lookup = {r["question_id"]: r for pair in plan.values() for r in pair}
    datasets = [
        ("fit", [[r] for r in lookup.values()]),
        ("test", test[:32]),
        (
            "vqa",
            [[r] for pair in json.load(open("results/vqa.json"))[:12] for r in pair],
        ),
    ]
    for name, rows in datasets:
        if name == "vqa":
            cache = torch.load(".cache/sub12.pt")
        print(name, len(rows), flush=True)
        for start in range(0, len(rows), 2):
            target = folder / f"{name}_{start}.pt"
            if target.exists():
                continue
            t = time.time()
            batch = rows[start : start + 2]
            x, mask, pos, end, a, b, width = run.pack(batch, cache)
            vis = torch.linspace(a, b - 1, 4).long().expand(len(x), end.size(1), 4)
            idx = torch.cat([vis, end[..., None] - torch.tensor([9, 7, 5, 0])], 2)
            record = []
            for i, block in enumerate(m.model.layers):
                acts = []

                def capture(mod, args):
                    acts.append(
                        args[0][torch.arange(len(x))[:, None, None], idx]
                        .flatten(0, 1)
                        .clone()
                    )

                handles = [
                    block.get_submodule(g[0]).register_forward_pre_hook(capture)
                    for g in run.groups
                ]
                x = block(x, attention_mask=mask, position_ids=pos, use_cache=False)[0]
                for h in handles:
                    h.remove()
                assert len(acts) == 4
                record.append(acts)
            torch.save(
                ([r["question_id"] for group in batch for r in group], record), target
            )
            print(name, start, round(time.time() - t, 2), flush=True)


if __name__ == "__main__":
    main()
