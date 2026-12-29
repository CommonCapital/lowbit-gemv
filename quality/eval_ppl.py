#!/usr/bin/env python3
"""Perplexity of a Hugging Face model with its layer weights quantized.

Quantizes every linear layer inside the decoder blocks. Embeddings and lm_head
stay unquantized, except with --export or --head. Weights are dequantized back to fp16 for the forward pass, so
this measures weight quantization only, not int8 activation rounding.

Configs:
  fp16                      no quantization
  minmax:B  mse:B  gptq:B   our format at B bits (4, 3 or 2)
  ggml:T                    a llama.cpp type (q4_0, q4_K, q3_K, q2_K, q2_0)

gptq and ggml use the same calibration text: gptq as its hessian, llama.cpp as
its importance matrix. By default it is an even mix of train (WikiText-2 train),
mbpp (Python tasks) and robots (chat, No Robots); with Wikipedia text alone, our
format loses much more on code. --calib-texts changes it. Scoring uses WikiText-2 test and
optionally code (HumanEval), js (HumanEval in JavaScript) and chat (Dolly).

--head scores every gptq and ggml config a second time ("+head") with the tied
embedding/lm_head quantized too: gptq to --head-bits, ggml to q6_K, the type
llama-quantize gives it in Q4_0 and Q4_K_M files.

--export F quantizes the tied embedding/lm_head too (to --head-bits, with GPTQ)
and writes the packed model for run/qwen.cu. Needs exactly one gptq config.

  eval_ppl.py --check ./dump_pack        self-test of the quantizers
  eval_ppl.py --model M --configs fp16 gptq:4 --out r.json
"""
import argparse
import json
import math
import subprocess
import time

import torch

from quantize import GROUP, QUANTIZERS, dequantize, gptq_codes, minmax_codes, pack, quantize_gptq

# Layers in one entry read the same input, so they share one hessian.
INPUT_GROUPS = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], ["self_attn.o_proj"],
                ["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]


def check(binary):
    torch.manual_seed(0)
    N, K = 64, 4096
    w = torch.randn(N, K) * 0.02
    w[0, :64] = 0.01            # constant group
    w[1, 5] = 1.5               # outlier
    w[2] *= 1e-3                # small weights
    w.numpy().tofile("w.f32")
    for bits in (4, 3, 2):
        subprocess.run([binary, "w.f32", "d.f32", str(N), str(K), str(bits), "p.bin"], check=True)
        ref = torch.from_file("d.f32", size=N * K, dtype=torch.float32).reshape(N, K).clone()
        mm, mse = QUANTIZERS["minmax"](w, bits), QUANTIZERS["mse"](w, bits)
        diff = (mm - ref).abs().max().item()
        err = lambda d: ((d - w) ** 2).reshape(-1, GROUP).sum(-1)
        worse = (err(mse) > err(mm) * (1 + 1e-5) + 1e-12).sum().item()
        print(f"{bits}-bit: max |python - pack_weights| = {diff:.1e}, groups where mse is worse than minmax: {worse}")
        assert diff < 1e-6 and worse == 0
        lo, hi, sm = pack(*minmax_codes(w, bits), bits)
        assert lo.numpy().tobytes() + hi.numpy().tobytes() + sm.numpy().tobytes() == open("p.bin", "rb").read()
        print(f"{bits}-bit: packed bytes are identical to pack_weights()")

    # GPTQ: fits the format, and lowers the output error on inputs it was not calibrated on.
    K = 512
    w = torch.randn(N, K) * 0.02
    mix = torch.randn(K, K) * torch.logspace(0, -2, K)[:, None]
    x, xt = torch.randn(4096, K) @ mix, torch.randn(4096, K) @ mix
    for bits in (4, 3, 2):
        g, mse = quantize_gptq(w, x.T @ x, bits), QUANTIZERS["mse"](w, bits)
        values = max(len(v.unique()) for v in g.reshape(-1, GROUP))
        out = lambda d: (((d - w) @ xt.T) ** 2).mean().sqrt().item()
        print(f"{bits}-bit: gptq output error {out(g):.2e} vs mse {out(mse):.2e}, max distinct values per group: {values}")
        assert values <= 2 ** bits and out(g) < out(mse)
    print("CHECK PASS")


def load_windows(tok, name, n, length, spread=False):
    from datasets import load_dataset
    if name == "code":
        text = "\n\n".join(r["prompt"] + r["canonical_solution"] for r in load_dataset("openai/openai_humaneval", split="test"))
    elif name == "js":
        text = "\n\n".join(r["prompt"] + r["canonical_solution"] for r in load_dataset("bigcode/humanevalpack", "js", split="test"))
    elif name == "mbpp":
        rows = load_dataset("google-research-datasets/mbpp", "full", split="train+validation+prompt+test")
        text = "\n\n".join(f"# {r['text']}\n{r['code']}\n\n" + "\n".join(r["test_list"]) for r in rows)
        text = text.replace("\r\n", "\n").replace("\t", "    ")
    elif name == "robots":
        rows = load_dataset("HuggingFaceH4/no_robots", split="train").select(range(2000))
        text = "\n\n".join("\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in r["messages"]) for r in rows)
    elif name == "chat":
        rows = load_dataset("databricks/databricks-dolly-15k", split="train[:3000]")
        text = "\n\n".join(f"User: {r['instruction']}\nAssistant: {r['response']}" for r in rows)
    else:
        text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=name)["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    total = len(ids) // length
    n = min(n, total)
    rows = ids[: total * length].reshape(total, length)
    return rows[torch.linspace(0, total - 1, n).long()] if spread else rows[:n]


def load_calibration(tok, names, n, length):
    """n windows, split evenly over the texts."""
    parts = [load_windows(tok, t, n // len(names) + (i < n % len(names)), length, spread=True) for i, t in enumerate(names)]
    print("calibration windows: " + ", ".join(f"{t} {len(p)}" for t, p in zip(names, parts)), flush=True)
    return torch.cat(parts)


@torch.no_grad()
def window_nll(model, windows, device):
    out = []
    for w in windows:
        w = w[None].to(device)
        logits = model(w, use_cache=False).logits[0, :-1]
        tgt, total = w[0, 1:], 0.0
        for i in range(0, len(tgt), 256):
            total += torch.nn.functional.cross_entropy(logits[i:i + 256].float(), tgt[i:i + 256], reduction="sum").item()
        out.append(total / len(tgt))
    return out


class Stop(Exception):
    pass


@torch.no_grad()
def first_block_inputs(model, windows, device):
    """Hidden states entering the first decoder block, and the arguments it is called with."""
    seen = {}

    def grab(_, args, kwargs):
        seen["x"], seen["args"], seen["kw"] = args[0], args[1:], kwargs
        raise Stop

    hook = model.model.layers[0].register_forward_pre_hook(grab, with_kwargs=True)
    xs = []
    for w in windows:
        try:
            model.model(w[None].to(device), use_cache=False)
        except Stop:
            xs.append(seen["x"])
    hook.remove()
    return xs, seen["args"], seen["kw"]


@torch.no_grad()
def gptq_layer(mod, h, bits, dtype, keep=False):
    """Quantize one layer in place. With keep, returns its packed matrix."""
    codes = gptq_codes(mod.weight.data, h, bits)
    parts = []
    for i, r in enumerate(mod.weight.data.split(16384)):
        part = [t[i * 16384:(i + 1) * 16384] for t in codes]
        r.copy_(dequantize(*part).to(dtype))
        if keep:
            parts.append(pack(*part, bits))
    return tuple(torch.cat(p) for p in zip(*parts)) if keep else None


@torch.no_grad()
def apply_gptq(model, windows, device, bits, dtype, keep=False):
    """Quantize block by block. Each block is calibrated on the output of the quantized blocks before it.

    Returns the packed matrices (with keep) and the hessian of the lm_head."""
    packed = {}
    xs, args, kw = first_block_inputs(model, windows, device)
    for li, block in enumerate(model.model.layers):
        mods = dict(block.named_modules())
        hess, hooks = {}, []

        def collect(key):
            def hook(_, inp):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                if key not in hess:
                    hess[key] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                hess[key].addmm_(x.T, x)
            return hook

        for names in INPUT_GROUPS:
            hooks.append(mods[names[0]].register_forward_pre_hook(collect(names[0])))
        for x in xs:
            block(x, *args, **kw)
        for h in hooks:
            h.remove()
        for names in INPUT_GROUPS:
            h = hess.pop(names[0])
            for n in names:
                packed[f"model.layers.{li}.{n}"] = gptq_layer(mods[n], h, bits, dtype, keep)
            del h
        for i, x in enumerate(xs):
            y = block(x, *args, **kw)
            xs[i] = y[0] if isinstance(y, tuple) else y
    h = 0
    for x in xs:
        v = model.model.norm(x).reshape(-1, x.shape[-1]).float()
        h = h + v.T @ v
    return packed, h


@torch.no_grad()
def importance(model, windows, device):
    """Mean squared input per column of every quantized layer (llama.cpp's importance matrix)."""
    acc, hooks = {}, []
    for li, block in enumerate(model.model.layers):
        mods = dict(block.named_modules())
        for names in INPUT_GROUPS:
            keys = [f"model.layers.{li}.{n}" for n in names]

            def hook(_, inp, keys=keys):
                v = (inp[0].reshape(-1, inp[0].shape[-1]).float() ** 2).mean(0) / len(windows)
                for k in keys:
                    acc[k] = acc.get(k, 0) + v
            hooks.append(mods[names[0]].register_forward_pre_hook(hook))
    for w in windows:
        v = model.model(w[None].to(device), use_cache=False).last_hidden_state
        v = (v.reshape(-1, v.shape[-1]).float() ** 2).mean(0) / len(windows)
        acc["lm_head"] = acc.get("lm_head", 0) + v
    for h in hooks:
        h.remove()
    return {k: v.cpu() for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--configs", nargs="+", default=["fp16"])
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--calib", type=int, default=64, help="calibration windows")
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--llama", default="llama.cpp", help="llama.cpp checkout with libggml-base built")
    ap.add_argument("--texts", nargs="+", default=["test"], help="test (WikiText-2), code, js, chat")
    ap.add_argument("--calib-texts", nargs="+", default=["train", "mbpp", "robots"],
                    help="train (WikiText-2), mbpp, robots")
    ap.add_argument("--head", action="store_true", help="also score with the embedding/lm_head quantized")
    ap.add_argument("--max-layers", type=int, help="keep only the first layers, to test this script quickly")
    ap.add_argument("--export", help="write the packed model here")
    ap.add_argument("--head-bits", type=int, default=4)
    ap.add_argument("--save-windows", help="write the WikiText-2 test windows for run_qwen nll")
    ap.add_argument("--out", default="ppl.json")
    a = ap.parse_args()
    if a.check:
        return check(a.check)
    if a.export and (len(a.configs) != 1 or not a.configs[0].startswith("gptq:")):
        ap.error("--export needs exactly one gptq config")
    if a.export and a.head:
        ap.error("--export already quantizes the embedding/lm_head")

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    model = AutoModelForCausalLM.from_pretrained(a.model, **{"dtype" if ver >= (4, 56) else "torch_dtype": dtype})
    if a.max_layers:
        model.model.layers = model.model.layers[:a.max_layers]
        model.config.num_hidden_layers = a.max_layers
    model = model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(a.model)
    texts = {t: load_windows(tok, t, a.windows, a.length) for t in a.texts}
    windows = texts[a.texts[0]]
    if a.save_windows:
        import numpy as np
        w = load_windows(tok, "test", a.windows, a.length).numpy().astype(np.int32)
        np.concatenate([np.array(w.shape, np.int32), w.reshape(-1)]).tofile(a.save_windows)
    if a.export or a.head:
        assert model.lm_head.weight is model.model.embed_tokens.weight, "--export and --head expect tied embeddings"
    calib = load_calibration(tok, a.calib_texts, a.calib, a.length)

    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in n]
    assert layers and all(m.weight.shape[1] % GROUP == 0 for _, m in layers)
    covered = {f"model.layers.{i}.{n}" for i in range(len(model.model.layers)) for g in INPUT_GROUPS for n in g}
    assert covered == {n for n, _ in layers}, "INPUT_GROUPS does not match this model"
    original = {n: m.weight.detach().cpu().clone() for n, m in layers}
    head = model.lm_head.weight.detach().cpu().clone()
    count = sum(w.numel() for w in original.values())
    print(f"{a.model}: {len(layers)} layers quantized, {count / 1e9:.2f}B weights, {len(windows)} test and "
          f"{len(calib)} calibration windows of {a.length} tokens, {device}", flush=True)

    ggml = imatrix = None
    if any(c.startswith("ggml:") for c in a.configs):
        from ggml_quant import Ggml
        ggml = Ggml(a.llama)
        t0 = time.time()
        imatrix = importance(model, calib, device)
        print(f"importance matrix: {time.time() - t0:.0f}s", flush=True)

    results = []

    def score(cfg, bpw, t0):
        se = ss = 0.0
        for n, m in layers:
            w = original[n].to(device).float()
            se += ((m.weight.data.float() - w) ** 2).sum().item()
            ss += (w ** 2).sum().item()
        t1 = time.time()
        nlls = {t: window_nll(model, w, device) for t, w in texts.items()}
        nll = nlls[a.texts[0]]
        r = {"config": cfg, "calib": a.calib_texts, "bpw": bpw, "ppl": math.exp(min(700, sum(nll) / len(nll))),
             "weight_err": math.sqrt(se / ss), "nll": nll, "texts": nlls, "quantize_seconds": t1 - t0, "eval_seconds": time.time() - t1}
        results.append(r)
        print(f"{cfg:15s} {bpw:5.2f} bpw  ppl {r['ppl']:9.3f}  weight err {100 * r['weight_err']:5.1f}%  "
              f"quantize {t1 - t0:.0f}s eval {r['eval_seconds']:.0f}s", flush=True)
        if len(nlls) > 1:
            print("           " + "  ".join(f"{t} {math.exp(sum(v) / len(v)):.3f}" for t, v in nlls.items()), flush=True)
        with open(a.out, "w") as f:
            json.dump({"model": a.model, "results": results}, f)

    for cfg in a.configs:
        t0 = time.time()
        name, _, arg = cfg.partition(":")
        model.lm_head.weight.data.copy_(head)
        for n, m in layers:
            m.weight.data.copy_(original[n])
        bpw = 16.0
        if name == "gptq":
            packed, hh = apply_gptq(model, calib, device, int(arg), dtype, bool(a.export))
            if a.export:
                from export import write_model
                packed["lm_head"] = gptq_layer(model.lm_head, hh, a.head_bits, dtype, True)
                write_model(a.export, model, packed, int(arg), a.head_bits)
            del packed
        elif name == "ggml":
            for n, m in layers:
                m.weight.data.copy_(ggml.roundtrip(original[n], arg, imatrix[n]))
            bpw = sum(original[n].numel() * ggml.bits_per_weight(arg, m.weight.shape[1]) for n, m in layers) / count
        elif name != "fp16":
            for n, m in layers:
                m.weight.data.copy_(QUANTIZERS[name](original[n].to(device), int(arg)))
        if name in ("gptq", *QUANTIZERS):
            bpw = int(arg) + 32 / GROUP
        score(cfg, bpw, t0)
        if a.head and name in ("gptq", "ggml"):
            t0 = time.time()
            if name == "gptq":
                gptq_layer(model.lm_head, hh, a.head_bits, dtype)
            else:
                model.lm_head.weight.data.copy_(ggml.roundtrip(head, "q6_K", imatrix["lm_head"]))
            score(cfg + "+head", bpw, t0)
    if device == "cuda":
        print(f"highest GPU memory use: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
