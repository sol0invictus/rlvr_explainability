"""Static/conditional extraction + full MATH-500 (N=500) bidirectional causal eval + Bias-RL comparison
on stock Qwen/Qwen2.5-7B (7.6B pretrained base, 28 layers x 3584).
"""

import argparse
import gc
import json
import math
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from environments.math_env import extract_model_answer, verify_math

MODEL_ID = "Qwen/Qwen2.5-7B"
LORA_DIR = "experiments/constant_nudge/results/qwen25_7b/math_r8"
BIAS_DIR = "experiments/constant_nudge/results/qwen25_7b/math_bias_rl"
OUT = "experiments/constant_nudge/results/qwen25_7b/pilot_math500"
SYS_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
L = 28


def mcnemar_exact(a, b):
    n10 = sum(1 for x, y in zip(a, b) if (not x["correct"]) and y["correct"])
    n01 = sum(1 for x, y in zip(a, b) if x["correct"] and (not y["correct"]))
    n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "p_exact": 1.0}
    k = min(n10, n01)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"n10": n10, "n01": n01, "p_exact": min(1.0, p)}


def load_math500(tok, n=500):
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(n))
    items = [{"idx": i, "question": x["problem"], "answer": x["answer"]} for i, x in enumerate(ds)]
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        for it in items
    ]
    return items, prompts


def load_adapter(adapter_dir, dev):
    with open(f"{adapter_dir}/adapter_config.json") as f:
        cfg = json.load(f)
    scale = cfg["lora_alpha"] / cfg["r"]
    out = {}
    with safe_open(f"{adapter_dir}/adapter_model.safetensors", framework="pt", device="cpu") as sf:
        for l in range(L):
            for m in MODS:
                p = f"base_model.model.model.layers.{l}.{m}"
                A = sf.get_tensor(f"{p}.lora_A.weight").float().to(dev)
                B = sf.get_tensor(f"{p}.lora_B.weight").float().to(dev) * scale
                out[(l, m)] = (A, B)
    return out


def install_vllm_hooks(llm, kind, vecs, scale=1.0, sign=1.0):
    def _setup(model):
        if hasattr(model, "_cn_handles"):
            for h in model._cn_handles:
                h.remove()
        model._cn_handles = []
        if kind is None:
            return
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        if kind == "resid":
            for l in range(L):
                v = (vecs[l] * (sign * scale)).to(dev, dtype=dtype)
                def mk(v=v):
                    def h(mod, inp, out):
                        return (out[0] + v,) + out[1:] if isinstance(out, tuple) else out + v
                    return h
                model._cn_handles.append(model.model.layers[l].register_forward_hook(mk()))
        elif kind == "mod_bias":
            for l in range(L):
                qkv = torch.cat([vecs[(l, "self_attn.q_proj")], vecs[(l, "self_attn.k_proj")], vecs[(l, "self_attn.v_proj")]], dim=0) * (sign * scale)
                o = vecs[(l, "self_attn.o_proj")] * (sign * scale)
                gu = torch.cat([vecs[(l, "mlp.gate_proj")], vecs[(l, "mlp.up_proj")]], dim=0) * (sign * scale)
                dn = vecs[(l, "mlp.down_proj")] * (sign * scale)
                for mod, b in [
                    (model.model.layers[l].self_attn.qkv_proj, qkv.to(dev, dtype=dtype)),
                    (model.model.layers[l].self_attn.o_proj, o.to(dev, dtype=dtype)),
                    (model.model.layers[l].mlp.gate_up_proj, gu.to(dev, dtype=dtype)),
                    (model.model.layers[l].mlp.down_proj, dn.to(dev, dtype=dtype)),
                ]:
                    def mk_b(b=b):
                        def h(m, inp, out):
                            return (out[0] + b,) + out[1:] if isinstance(out, tuple) else out + b
                        return h
                    model._cn_handles.append(mod.register_forward_hook(mk_b()))
    llm.apply_model(_setup)


def run_eval(llm, items, prompts, lora_req=None):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999, stop=["<|im_end|>", "<|endoftext|>"])
    t0 = time.time()
    outs = llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    rows, acc, box, cut = [], 0, 0, 0
    for it, t, o in zip(items, texts, outs):
        pred, _ = extract_model_answer(t)
        ok = verify_math(pred, it["answer"])
        acc += ok
        box += ("\\boxed{" in t)
        cut += (o.outputs[0].finish_reason == "length")
        rows.append({"idx": it["idx"], "correct": ok, "extracted": pred, "gold": it["answer"], "response": t})
    n = len(items)
    res = {
        "acc": round(acc / n, 4),
        "boxed_rate": round(box / n, 4),
        "cutoff_rate": round(cut / n, 4),
        "mean_chars": round(sum(len(t) for t in texts) / n, 1),
        "num_samples": n,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return res, rows


def phase_extract():
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    items, prompts = load_math500(tok, n=500)

    full_cache = f"{OUT}/eval/full_lora.json"
    if not os.path.exists(full_cache):
        from vllm import LLM
        from vllm.lora.request import LoRARequest
        llm = LLM(
            model=MODEL_ID, dtype="bfloat16", max_model_len=2048,
            gpu_memory_utilization=0.88, seed=9999,
            enable_lora=True, max_lora_rank=16,
            enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
        )
        m, rows = run_eval(llm, items, prompts, lora_req=LoRARequest("q25_7b_math", 1, LORA_DIR))
        with open(full_cache, "w") as f:
            json.dump({**m, "rows": rows}, f)
        print(f"  [Qwen2.5-7B LoRA full N=500] acc={m['acc']:.4f} box={m['boxed_rate']:.3f} cut={m['cutoff_rate']:.3f} chars={m['mean_chars']:.0f} ({m['elapsed_s']}s)", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    full_rows = json.load(open(full_cache))["rows"]
    seqs = []
    for p, r in zip(prompts[:24], full_rows[:24]):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs.append((pi, ri))

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    ad = load_adapter(LORA_DIR, dev)
    gen = torch.Generator(device=dev).manual_seed(0)
    rand_ad = {}
    for k, (A, B) in ad.items():
        rA = torch.randn(A.shape, generator=gen, device=dev)
        rB = torch.randn(B.shape, generator=gen, device=dev)
        rA *= A.norm() / (rA.norm() + 1e-12)
        rB *= B.norm() / (rB.norm() + 1e-12)
        rand_ad[k] = (rA, rB)

    lin = {}
    for l in range(L):
        layer = model.model.layers[l]
        for m in MODS:
            sub = layer
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub

    cur = {"mask": None}
    mod_sum = {tag: {} for tag in ("learned", "random")}
    mod_sq = {tag: {} for tag in ("learned", "random")}
    handles = []
    for (l, m), sub in lin.items():
        def mk(l=l, m=m):
            def h(mod, inp, out):
                x = inp[0][0][cur["mask"]].float()
                for tag, fac in (("learned", ad), ("random", rand_ad)):
                    A, B = fac[(l, m)]
                    z = ((x @ A.T) @ B.T).double()
                    s = z.sum(0)
                    mod_sum[tag][(l, m)] = s if (l, m) not in mod_sum[tag] else mod_sum[tag][(l, m)] + s
                    mod_sq[tag][(l, m)] = mod_sq[tag].get((l, m), 0.0) + float((z ** 2).sum().item())
            return h
        handles.append(sub.register_forward_hook(mk()))

    ntok = 0
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            ntok += len(ri)
            model(input_ids=ids, use_cache=False)
    for h in handles:
        h.remove()

    mod_mean = {k: (v / ntok).float().cpu() for k, v in mod_sum["learned"].items()}
    mod_r2 = {tag: round(sum(float((mod_sum[tag][k] ** 2).sum().item()) / ntok for k in mod_sum[tag]) / max(sum(mod_sq[tag].values()), 1e-12), 4) for tag in ("learned", "random")}

    active = {"fac": None}
    ad_h = []
    for (l, m), sub in lin.items():
        def mk_a(l=l, m=m):
            def h(mod, inp, out):
                if active["fac"] is None:
                    return out
                A, B = active["fac"][(l, m)]
                return out + ((inp[0].float() @ A.T) @ B.T).to(out.dtype)
            return h
        ad_h.append(sub.register_forward_hook(mk_a()))

    cur_inc = [None] * L
    blk_h = []
    for l, layer in enumerate(model.model.layers):
        def mk_b(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                cur_inc[l] = (h_out - h_in)[cur["mask"]].float().clone()
            return h
        blk_h.append(layer.register_forward_hook(mk_b()))

    d_sum = {tag: [None] * L for tag in ("learned", "random")}
    d_sq = {tag: [0.0] * L for tag in ("learned", "random")}
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            active["fac"] = None
            model(input_ids=ids, use_cache=False)
            base_inc = [cur_inc[l] for l in range(L)]
            for tag, fac in (("learned", ad), ("random", rand_ad)):
                active["fac"] = fac
                model(input_ids=ids, use_cache=False)
                for l in range(L):
                    d = (cur_inc[l] - base_inc[l]).double()
                    d_sum[tag][l] = d.sum(0) if d_sum[tag][l] is None else d_sum[tag][l] + d.sum(0)
                    d_sq[tag][l] += float((d ** 2).sum().item())
    for h in ad_h + blk_h:
        h.remove()

    resid_mean = {l: (d_sum["learned"][l] / ntok).float().cpu() for l in range(L)}
    resid_r2 = {tag: round(sum(float((d_sum[tag][l] ** 2).sum().item()) / ntok for l in range(L)) / max(sum(d_sq[tag]), 1e-12), 4) for tag in ("learned", "random")}
    per_layer_r2 = {
        tag: [round(float((d_sum[tag][l] ** 2).sum().item()) / ntok / max(d_sq[tag][l], 1e-12), 4) for l in range(L)]
        for tag in ("learned", "random")
    }
    resid_r2_unweighted = {tag: round(sum(per_layer_r2[tag]) / L, 4) for tag in ("learned", "random")}
    resid_r2_by_q = {
        tag: {f"q{i}": round(sum(per_layer_r2[tag][i*7:(i+1)*7]) / 7, 4) for i in range(4)}
        for tag in ("learned", "random")
    }

    print(f"  [Qwen2.5-7B MATH-500] mod_R2={mod_r2['learned']:.4f} (rand={mod_r2['random']:.4f}) | resid_R2={resid_r2['learned']:.4f} (unw={resid_r2_unweighted['learned']:.4f}, rand={resid_r2['random']:.4f}) | ntok={ntok}", flush=True)
    torch.save({
        "mod_mean": mod_mean, "resid_mean": resid_mean, "mod_r2": mod_r2,
        "resid_r2": resid_r2, "per_layer_r2": per_layer_r2,
        "resid_r2_unweighted": resid_r2_unweighted, "resid_r2_by_q": resid_r2_by_q, "ntok": ntok,
    }, f"{OUT}/static_vectors.pt")
    with open(f"{OUT}/extract_summary.json", "w") as f:
        json.dump({
            "mod_r2": mod_r2, "resid_r2": resid_r2, "resid_r2_unweighted": resid_r2_unweighted,
            "resid_r2_by_q": resid_r2_by_q, "per_layer_r2": per_layer_r2, "ntok": ntok,
        }, f, indent=2)


def phase_causal():
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    items, prompts = load_math500(tok, n=500)
    sv = torch.load(f"{OUT}/static_vectors.pt", map_location="cpu", weights_only=False)
    resid_mean, mod_mean = sv["resid_mean"], sv["mod_mean"]

    gen_cpu = torch.Generator().manual_seed(0)
    rand_resid = {}
    for l in range(L):
        r = torch.randn(resid_mean[l].shape, generator=gen_cpu)
        r *= resid_mean[l].norm() / (r.norm() + 1e-12)
        rand_resid[l] = r

    from vllm import LLM
    from vllm.lora.request import LoRARequest
    llm = LLM(
        model=MODEL_ID, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.88, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    lora_req = LoRARequest("q25_7b_math", 1, LORA_DIR)

    plan = [
        ("base", None, None, 1.0, 1.0, None),
        ("rand_resid_steer", "resid", rand_resid, 1.0, 1.0, None),
        ("resid_steer_all", "resid", resid_mean, 1.0, 1.0, None),
        ("resid_steer_1.5", "resid", resid_mean, 1.5, 1.0, None),
        ("static_mod_bias", "mod_bias", mod_mean, 1.0, 1.0, None),
        ("full_lora", None, None, 1.0, 1.0, lora_req),
        ("full_minus_rand", "resid", rand_resid, 1.0, -1.0, lora_req),
        ("full_minus_resid_mean", "resid", resid_mean, 1.0, -1.0, lora_req),
        ("cond_only", "mod_bias", mod_mean, 1.0, -1.0, lora_req),
    ]
    for st in (50, 100):
        bp = f"{BIAS_DIR}/checkpoint-{st}/bias_vectors.pt"
        if os.path.exists(bp):
            bv = torch.load(bp, map_location="cpu", weights_only=False)["resid_mean"]
            plan.append((f"bias_rl_step{st}", "resid", bv, 1.0, 1.0, None))

    res_all, rows_all = {}, {}
    for name, kind, vecs, sc, sign, lreq in plan:
        cp = f"{OUT}/eval/{name}.json"
        if os.path.exists(cp):
            d = json.load(open(cp))
            m = {k: v for k, v in d.items() if k != "rows"}
            rows = d["rows"]
            print(f"  [CACHED] {name:24s} acc={m['acc']:.4f} box={m['boxed_rate']:.3f} cut={m['cutoff_rate']:.3f} chars={m['mean_chars']:.0f}", flush=True)
        else:
            install_vllm_hooks(llm, kind, vecs, scale=sc, sign=sign)
            m, rows = run_eval(llm, items, prompts, lora_req=lreq)
            with open(cp, "w") as f:
                json.dump({**m, "rows": rows}, f)
            print(f"  {name:24s} acc={m['acc']:.4f} box={m['boxed_rate']:.3f} cut={m['cutoff_rate']:.3f} chars={m['mean_chars']:.0f} ({m['elapsed_s']}s)", flush=True)
        res_all[name] = m
        rows_all[name] = rows

    mc = {"vs_base": {}, "vs_full": {}}
    for name in res_all:
        if name != "base":
            mc["vs_base"][name] = mcnemar_exact(rows_all["base"], rows_all[name])
        if name != "full_lora":
            mc["vs_full"][name] = mcnemar_exact(rows_all["full_lora"], rows_all[name])

    summary = {"model": MODEL_ID, "N": 500, "extract": {"mod_r2": sv["mod_r2"], "resid_r2": sv["resid_r2"], "ntok": sv["ntok"]}, "causal": res_all, "mcnemar": mc}
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== QWEN2.5-7B MATH-500 (N=500) MCNEMAR SUMMARY ===", flush=True)
    for k, v in mc["vs_base"].items():
        print(f"  base -> {k:24s}: +{v['n10']}/-{v['n01']}  p={v['p_exact']:.3e}", flush=True)
    if "full_minus_resid_mean" in mc["vs_full"]:
        v = mc["vs_full"]["full_minus_resid_mean"]
        print(f"  full -> full_minus_resid_mean   : +{v['n10']}/-{v['n01']}  p={v['p_exact']:.3e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["extract", "causal"], required=True)
    args = ap.parse_args()
    if args.phase == "extract":
        phase_extract()
    else:
        phase_causal()


if __name__ == "__main__":
    main()
