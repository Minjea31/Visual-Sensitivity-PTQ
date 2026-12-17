import torch
import numpy as np
import json
import sys
import time
import random
from pathlib import Path
from collections import defaultdict
from vision import load, root
from rptq.extra_ptq import signed
from rptq.evaluation import linear_weights, set_weight
from rptq.replicate_eval import fast, groups
from rptq.grid import curvature
from rptq.replicate_curvature import curvature_factors, dual_blocks, round_dual
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


def pope():
    d = defaultdict(list)
    for r in map(json.loads, (root / "questions.jsonl").read_text().splitlines()):
        if r["category"] == "random":
            d[r["image"]].append(r)
    keys = sorted(d)
    random.Random(82).shuffle(keys)
    return [d[k] for k in keys[:48]], [d[k] for k in keys[48:]]


def prompt(text):
    from tinyllava.conversation import conv_templates
    from tinyllava.mm_utils import tokenizer_image_token

    conv = conv_templates["v1"].copy()
    conv.append_message(conv.roles[0], "<image>\n" + text)
    conv.append_message(conv.roles[1], None)
    ids = tokenizer_image_token(conv.get_prompt(), tok, -200, return_tensors="pt")
    j = ids.tolist().index(-200)
    return ids[:j], ids[j + 1 :]


def pack(rows, cache):
    # The image prefix is shared. Each question attends only to the prefix and its own history.
    device = m.device
    batch = len(rows)
    n = len(rows[0])
    pre, t = prompt(rows[0][0]["text"])
    tail = [[prompt(r["text"])[1] for r in group] for group in rows]
    a = len(pre)
    b = a + 729
    width = max(len(s) for group in tail for s in group)
    total = b + width * n
    pos = torch.arange(total).repeat(batch, 1)
    ends = torch.empty((batch, n), dtype=torch.long)
    ids = torch.zeros((batch, n, width), dtype=torch.long)
    for i, group in enumerate(tail):
        for j, s in enumerate(group):
            ids[i, j, : len(s)] = s
            ends[i, j] = b + j * width + len(s) - 1
    pos[:, b:] = torch.arange(b, b + width).repeat(n)
    mask = torch.ones(total, total, device=device, dtype=torch.bool).tril()
    for j in range(1, n):
        mask[b + j * width : b + (j + 1) * width, b : b + j * width] = False
    bias = (
        torch.zeros_like(mask, dtype=m.dtype)
        .masked_fill_(~mask, -torch.inf)[None, None]
        .expand(batch, 1, -1, -1)
    )
    x = torch.cat(
        [
            m.model.embed_tokens(pre.to(device))[None].expand(batch, -1, -1),
            torch.stack([cache[g[0]["image"]] for g in rows]).to(device),
            m.model.embed_tokens(ids.to(device).flatten(1)),
        ],
        1,
    )
    return x, bias, pos.to(device), ends.to(device), a, b, width


def calibration_pairs(cal, seed):
    rng = random.Random(seed)
    candidates = [
        (x, y)
        for g in cal
        for x in g
        if x["label"] == "yes"
        for f in cal
        for y in f
        if y["label"] == "no" and x["text"] == y["text"]
    ]
    rng.shuffle(candidates)
    used = set()
    picked = []
    for a, b in candidates:
        if not {a["image"], b["image"]} & used:
            picked.extend([a, b])
            used.update([a["image"], b["image"]])
        if len(picked) == 16:
            break
    assert len(used) == 16
    return picked


def quantize(mode, cal, cache, seed):
    if mode == "fp16":
        return
    if mode.startswith("rtn"):
        for layer in m.model.layers:
            for k, w in linear_weights(layer).items():
                set_weight(layer, k, signed(w, int(mode[-1])).weight())
        return
    device = m.device
    selected = calibration_pairs(cal, seed)
    Path(f"results/fit_{seed}.json").write_text(json.dumps(selected))
    x, mask, pos, end, a, b, width = pack([[r] for r in selected], cache)
    ii = torch.arange(len(x), device=device)[:, None]
    idx = torch.cat(
        [
            torch.linspace(a, b - 1, 4, device=device).long().expand(len(x), 4),
            end - torch.tensor([9, 7, 5, 0], device=device),
        ],
        1,
    )
    for layer in m.model.layers:
        acts = {}
        hooks = [
            layer.get_submodule(g[0]).register_forward_pre_hook(
                lambda mod, args, key=g[0]: acts.update(
                    {key: args[0][ii, idx].flatten(0, 1)}
                )
            )
            for g in groups
        ]
        layer(x, attention_mask=mask, position_ids=pos, use_cache=False)
        for h in hooks:
            h.remove()
        w = linear_weights(layer)
        for g in groups:
            inp = acts[g[0]]
            if mode.startswith(("paired", "shuffle", "gptq")):
                design = inp.float()
                if not mode.startswith("gptq"):
                    text = design.view(16, 8, -1)[:, 4:]
                    no = text[1::2]
                    if mode.startswith("shuffle"):
                        no = no.roll(1, 0)
                    delta = (text[::2] - no).flatten(0, 1)
                    alpha = 0.5 * design.norm() / delta.norm().clamp_min(1e-8)
                    design = torch.cat([design, alpha * delta])
                f = curvature(design, 0.1)
            else:
                z, d, _ = curvature_factors(inp, 4, "global")
                blocks, norm = dual_blocks(z, d, 128)
            for key in g:
                grid = signed(w[key], int(mode[-1]))
                q = (
                    fast(w[key], f, grid)
                    if not mode.startswith("pooled")
                    else round_dual(w[key], grid, z, blocks, norm, solver=fast)
                )
                set_weight(layer, key, q.weight())
        x = layer(x, attention_mask=mask, position_ids=pos, use_cache=False)[0]


def evaluate(rows, cache, verify):
    x, mask, pos, end, a, b, width = pack(rows, cache)
    device = m.device
    B, n = end.shape
    ii = torch.arange(B, device=device)[:, None]
    if verify:
        initial = x
    features = []
    attention = []
    text = (
        torch.arange(width, device=device)[None, None, :]
        + b
        + torch.arange(n, device=device)[None, :, None] * width
    )
    valid = ((text <= end[:, :, None] - 5) & (text >= text[:, :, :1] + 2)).half()
    assert valid.sum(-1).min() > 0
    for layer in m.model.layers:
        att = layer.self_attn
        states = []

        def capture(module, args, out):
            states.append(out)

        hooks = [
            proj.register_forward_hook(capture) for proj in [att.q_proj, att.k_proj]
        ]
        x = layer(
            x,
            attention_mask=mask,
            position_ids=pos,
            use_cache=False,
        )[0]
        for h in hooks:
            h.remove()
        q, k = states
        length = x.size(1)
        q, k = apply_rotary_pos_emb(
            q.view(B, length, 32, 64).transpose(1, 2),
            k.view(B, length, 4, 64).transpose(1, 2),
            *att.rotary_emb(k, seq_len=length),
            pos,
        )
        q = q.transpose(1, 2)[ii, end].transpose(1, 2)
        scores = (q @ repeat_kv(k, 8).transpose(-2, -1)).float() / 64**0.5 + mask[:, 0][
            ii, end
        ][:, None]
        attention.append(scores.softmax(-1)[:, :, :, a:b].sum(-1).mean(1))
        im = x[:, a:b].mean(1)[:, None].expand(-1, n, -1)
        txt = (x[:, b:].reshape(B, n, width, -1) * valid[..., None]).sum(2) / valid.sum(
            2, keepdim=True
        )
        features.append(torch.stack([im, txt, x[ii, end]], dim=2))
    pred = torch.nn.functional.linear(
        m.model.norm(x[ii, end]), m.lm_head.weight[tokens]
    ).float()
    if verify:
        for col in {0, n - 1}:
            t = int(end[0, col])
            ids = torch.cat(
                [initial[:1, :b], initial[:1, b + col * width : t + 1]], dim=1
            )
            if device.type == "cpu":
                length = ids.shape[1]
                causal = torch.full((1, 1, length, length), -torch.inf).triu(1)
                for block in m.model.layers:
                    ids = block(
                        ids,
                        attention_mask=causal,
                        position_ids=torch.arange(length)[None],
                        use_cache=False,
                    )[0]
                ref = m.model.norm(ids[:, -1])
            else:
                ref = m.model(inputs_embeds=ids, use_cache=False).last_hidden_state[
                    :, -1
                ]
            logits = m.lm_head(ref)[0, tokens].float()
            print("reference", col, logits.tolist(), pred[0, col].tolist())
            torch.testing.assert_close(pred[0, col], logits, atol=0.15, rtol=0.01)
    return (
        torch.stack(features, 2).flatten(0, 1).cpu(),
        torch.stack(attention, 2).flatten(0, 1).cpu(),
        (pred[:, :, 0] - pred[:, :, 1]).flatten().cpu(),
    )


@torch.inference_mode()
def main():
    global m, tok, tokens
    device = "cuda"
    torch.set_num_threads(4)
    dataset = sys.argv[1]
    cal, rows = pope()
    cc = torch.load(".cache/pope.pt")
    cache = cc
    if dataset == "vqa":
        cache = torch.load(".cache/vqa.pt")
        rows = [[r] for pair in json.load(open("results/vqa.json")) for r in pair]
    elif dataset == "extension":
        rows = rows[96:]
    elif dataset == "pilot":
        rows = rows[:96]
    else:
        assert dataset == "pope"
    Path(f"results/{dataset}_rows.json").write_text(json.dumps(sum(rows, [])))
    tok, m, _, _ = load()
    tokens = [tok.encode(word, add_special_tokens=False) for word in ["Yes", "No"]]
    assert all(len(t) == 1 for t in tokens)
    tokens = [t[0] for t in tokens]
    orig = [
        {k: w.cpu() for k, w in linear_weights(block).items()}
        for block in m.model.layers
    ]
    for tag in sys.argv[2:]:
        start = time.time()
        mode, _, seed = tag.partition("_")
        for layer, values in zip(m.model.layers, orig):
            for k, w in values.items():
                set_weight(layer, k, w.to(device))
        quantize(mode, cal, cc, int(seed or 0))
        print(dataset, tag, "ready", time.time() - start)
        out = []
        for i in range(0, len(rows), 8):
            out.append(evaluate(rows[i : i + 8], cache, i == 0))
            if i % 80 == 0:
                print(tag, i, round(time.time() - start, 1))
        h, att, logit = [torch.cat(z) for z in zip(*out)]
        assert torch.isfinite(h).all() and torch.isfinite(logit).all()
        torch.save(h, f".cache/{dataset}_{tag}.pt")
        np.savez(
            f"results/{dataset}_{tag}.npz", attention=att.numpy(), score=logit.numpy()
        )
        y = torch.tensor([r["label"] == "yes" for g in rows for r in g])
        print(
            tag,
            "accuracy",
            ((logit >= 0) == y).float().mean().item(),
            time.time() - start,
        )
        del out, h


if __name__ == "__main__":
    main()
