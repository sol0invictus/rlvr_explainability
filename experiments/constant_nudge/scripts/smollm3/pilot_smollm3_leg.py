"""Cross-family Constant Nudge replication on HuggingFaceTB/SmolLM3-3B (leg_counting, r=8 LoRA).

Step 1: Score base + LoRA checkpoints (50, 100, 150, 200, 250) on N=200 held-out prompts (vLLM).
Step 2: Measure base_resid_rms.json + extract module means z_bar and exact block residual deltas
        d_bar on best checkpoint; compute mod R^2_const and resid R^2_const vs norm-matched random.
Step 3: Causal interventions on N=200 held-out prompts:
        base, rand_resid_steer, resid_steer_all, resid_steer_0.5, resid_steer_1.5, resid_steer_q1,
        static_mod_bias, full, full_minus_resid_mean, cond_only.

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/smollm3/pilot_smollm3_leg.py
"""

import gc
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import reasoning_gym
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
RUN_DIR = "experiments/constant_nudge/results/smollm3/leg_counting_r8"
OUT = "experiments/constant_nudge/results/smollm3/pilot_leg_counting"
SYS_PROMPT = "/no_think\nYou are a helpful assistant. Think step-by-step concisely, then put your final answer inside <answer> and </answer> tags."

MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
L = 36

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)


def load_lora_gpu(path, dev):
    cfg = json.load(open(f"{path}/adapter_config.json"))
    s = cfg["lora_alpha"] / cfg["r"]
    out = {}
    with safe_open(f"{path}/adapter_model.safetensors", "pt") as f:
        for l in range(L):
            for m in MODS:
                st = f"base_model.model.model.layers.{l}.{m}"
                A = f.get_tensor(st + ".lora_A.weight").float().to(dev)
                B = f.get_tensor(st + ".lora_B.weight").float().to(dev) * s
                out[(l, m)] = (A, B)
    return out


def add_to_out(out, delta):
    if torch.is_tensor(out):
        return out + delta
    return (out[0] + delta,) + out[1:]


def score_vllm_run(llm, ds, items, prompts, max_tokens, lora_req=None):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=max_tokens, seed=9999)
    t0 = time.time()
    outs = llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    cutoffs = sum(1 for o in outs if o.outputs[0].finish_reason == "length")
    res, samples = elv.score("leg_counting", ds, items, texts)
    res["mean_chars"] = round(sum(len(t) for t in texts) / len(texts), 1)
    res["cutoff_rate"] = round(cutoffs / len(texts), 4)
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res, samples


def step1_score_checkpoints(ds, items, prompts):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    print("\n=== STEP 1: Score base + SmolLM3-3B LoRA checkpoints (N=200) ===", flush=True)
    llm = LLM(
        model=MODEL_ID, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.75, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    ckpts = {}
    res, samps = score_vllm_run(llm, ds, items, prompts, 1024, None)
    ckpts["base"] = res
    json.dump({"metrics": res, "samples": samps}, open(f"{OUT}/eval/ckpt_base.json", "w"), indent=2)
    print(f"  base     | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)", flush=True)

    for idx, st in enumerate([50, 100, 150, 200, 250], start=1):
        p = f"{RUN_DIR}/checkpoint-{st}"
        if not os.path.exists(f"{p}/adapter_model.safetensors"):
            continue
        req = LoRARequest(f"step{st}", idx, p)
        res, samps = score_vllm_run(llm, ds, items, prompts, 1024, req)
        ckpts[f"step{st}"] = res
        json.dump({"metrics": res, "samples": samps}, open(f"{OUT}/eval/ckpt_step{st}.json", "w"), indent=2)
        print(f"  step{st:<4d} | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    best = max([k for k in ckpts if k.startswith("step")], key=lambda k: (ckpts[k]["acc_strict"], int(k[4:])))
    print(f"Best checkpoint: {best} (strict={ckpts[best]['acc_strict']:.3f})", flush=True)
    return ckpts, best


def step2_extract(best_name, tok, items, n_extract=40, max_resp=512):
    print(f"\n=== STEP 2: Extract static vectors & R^2_const on SmolLM3-3B {best_name} ===", flush=True)
    t0 = time.time()
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    ckpt_path = f"{RUN_DIR}/checkpoint-{best_name[4:]}"
    ad = load_lora_gpu(ckpt_path, dev)

    gen = torch.Generator(device=dev).manual_seed(0)
    rand_ad = {}
    for k, (A, B) in ad.items():
        Ar = torch.randn(A.shape, generator=gen, device=dev)
        Br = torch.randn(B.shape, generator=gen, device=dev)
        Br *= torch.linalg.norm(B @ A) / torch.linalg.norm(Br @ Ar)
        rand_ad[k] = (Ar, Br)

    lin = {}
    for l, layer in enumerate(model.model.layers):
        for m in MODS:
            sub = layer
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub

    rows = json.load(open(f"{OUT}/eval/ckpt_{best_name}.json"))["samples"][:n_extract]
    seqs = []
    for r in rows:
        p = tok.apply_chat_template(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": items[r["idx"]]["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:max_resp]
        if ri:
            seqs.append((pi, ri))

    # A1: module-level R^2_const
    mod_sum = {"learned": {}, "random": {}}
    mod_sq = {"learned": defaultdict(float), "random": defaultdict(float)}
    cur = {"mask": None}
    handles = []
    for (l, m), sub in lin.items():
        def mk(l=l, m=m):
            def h(mod, inp, out):
                x = inp[0][0][cur["mask"]].float()
                for tag, fac in (("learned", ad), ("random", rand_ad)):
                    A, B = fac[(l, m)]
                    z = (x @ A.T) @ B.T
                    s = z.sum(dim=0).double()
                    mod_sum[tag][(l, m)] = s if (l, m) not in mod_sum[tag] else mod_sum[tag][(l, m)] + s
                    mod_sq[tag][(l, m)] += float((z.double() ** 2).sum().item())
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
    mod_r2 = {}
    for tag in ("learned", "random"):
        tot_e = sum(mod_sq[tag].values())
        tot_s = sum(float((mod_sum[tag][k] ** 2).sum().item()) / ntok for k in mod_sum[tag])
        by_q = {}
        for q in range(4):
            ks = [(l, m) for l in range(q * 9, (q + 1) * 9) for m in MODS]
            e = sum(mod_sq[tag][k] for k in ks)
            s = sum(float((mod_sum[tag][k] ** 2).sum().item()) / ntok for k in ks)
            by_q[f"q{q}"] = round(s / max(e, 1e-12), 4)
        mod_r2[tag] = {"overall": round(tot_s / max(tot_e, 1e-12), 4), "by_q": by_q}

    # A2: block-level incremental residual delta + base_resid_rms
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
    cur_hout = [None] * L
    blk_h = []
    for l, layer in enumerate(model.model.layers):
        def mk_b(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                cur_inc[l] = (h_out - h_in)[cur["mask"]].float().clone()
                cur_hout[l] = h_out[cur["mask"]].float().clone()
            return h
        blk_h.append(layer.register_forward_hook(mk_b()))

    d_sum = {tag: [None] * L for tag in ("learned", "random")}
    d_sq = {tag: [0.0] * L for tag in ("learned", "random")}
    base_sq = [0.0] * L
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            active["fac"] = None
            model(input_ids=ids, use_cache=False)
            base_inc = [cur_inc[l] for l in range(L)]
            for l in range(L):
                base_sq[l] += float((cur_hout[l].double() ** 2).sum().item())
            for tag, fac in (("learned", ad), ("random", rand_ad)):
                active["fac"] = fac
                model(input_ids=ids, use_cache=False)
                for l in range(L):
                    d = (cur_inc[l] - base_inc[l]).double()
                    d_sum[tag][l] = d.sum(0) if d_sum[tag][l] is None else d_sum[tag][l] + d.sum(0)
                    d_sq[tag][l] += float((d ** 2).sum().item())

    for h in ad_h + blk_h:
        h.remove()

    hidden = model.config.hidden_size
    base_rms = [round((base_sq[l] / (ntok * hidden)) ** 0.5, 5) for l in range(L)]
    json.dump(base_rms, open(f"{OUT}/base_resid_rms.json", "w"), indent=2)
    print(f"  SmolLM3 base_resid_rms: L0={base_rms[0]:.3f} L9={base_rms[9]:.3f} L18={base_rms[18]:.3f} L27={base_rms[27]:.3f} L35={base_rms[35]:.3f}", flush=True)

    resid_mean = {l: (d_sum["learned"][l] / ntok).float().cpu() for l in range(L)}
    resid_r2 = {}
    for tag in ("learned", "random"):
        tot_e = sum(d_sq[tag])
        tot_s = sum(float((d_sum[tag][l] ** 2).sum().item()) / ntok for l in range(L))
        by_q = {}
        for q in range(4):
            ls = range(q * 9, (q + 1) * 9)
            e = sum(d_sq[tag][l] for l in ls)
            s = sum(float((d_sum[tag][l] ** 2).sum().item()) / ntok for l in ls)
            by_q[f"q{q}"] = round(s / max(e, 1e-12), 4)
        resid_r2[tag] = {"overall": round(tot_s / max(tot_e, 1e-12), 4), "by_q": by_q}

    print(f"  mod R^2: learned={mod_r2['learned']['overall']:.4f} (rand={mod_r2['random']['overall']:.4f})", flush=True)
    print(f"  res R^2: learned={resid_r2['learned']['overall']:.4f} (rand={resid_r2['random']['overall']:.4f})", flush=True)
    torch.save({"mod_mean": mod_mean, "resid_mean": resid_mean, "best_ckpt": best_name}, f"{OUT}/static_vectors.pt")

    del model, ad, rand_ad
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Step 2 done in {time.time() - t0:.1f}s (ntok={ntok})", flush=True)
    return {"ntok": ntok, "mod_r2": mod_r2, "resid_r2": resid_r2, "base_resid_rms": base_rms}, mod_mean, resid_mean


def install_vllm_hooks(llm, kind, vecs, scale=1.0, layers_subset=None, sign=1.0):
    def _setup(model):
        if hasattr(model, "_cn_handles"):
            for h in model._cn_handles:
                h.remove()
        model._cn_handles = []
        if kind is None:
            return
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        ls = set(range(L)) if layers_subset is None else set(layers_subset)

        if kind == "resid":
            for l in ls:
                v = (vecs[l] * (sign * scale)).to(dev, dtype=dtype)
                def mk(v=v):
                    def h(mod, inp, out):
                        return add_to_out(out, v)
                    return h
                model._cn_handles.append(model.model.layers[l].register_forward_hook(mk()))
        elif kind == "mod_bias":
            for l in ls:
                layer = model.model.layers[l]
                qkv_b = torch.cat([
                    vecs[(l, "self_attn.q_proj")],
                    vecs[(l, "self_attn.k_proj")],
                    vecs[(l, "self_attn.v_proj")],
                ], dim=0).mul(sign * scale).to(dev, dtype=dtype)
                o_b = vecs[(l, "self_attn.o_proj")].mul(sign * scale).to(dev, dtype=dtype)
                gu_b = torch.cat([
                    vecs[(l, "mlp.gate_proj")],
                    vecs[(l, "mlp.up_proj")],
                ], dim=0).mul(sign * scale).to(dev, dtype=dtype)
                d_b = vecs[(l, "mlp.down_proj")].mul(sign * scale).to(dev, dtype=dtype)

                def mk_b(b):
                    def h(mod, inp, out):
                        return add_to_out(out, b)
                    return h

                model._cn_handles.append(layer.self_attn.qkv_proj.register_forward_hook(mk_b(qkv_b)))
                model._cn_handles.append(layer.self_attn.o_proj.register_forward_hook(mk_b(o_b)))
                model._cn_handles.append(layer.mlp.gate_up_proj.register_forward_hook(mk_b(gu_b)))
                model._cn_handles.append(layer.mlp.down_proj.register_forward_hook(mk_b(d_b)))

    llm.apply_model(_setup)


def step3_causal(best_name, ds, items, prompts, mod_mean, resid_mean):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    print(f"\n=== STEP 3: Causal interventions on SmolLM3-3B {best_name} (N=200) ===", flush=True)
    llm = LLM(
        model=MODEL_ID, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.75, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    ckpt_path = f"{RUN_DIR}/checkpoint-{best_name[4:]}"
    lora_req = LoRARequest("best", 1, ckpt_path)

    # Norm-matched random residual vectors
    gen = torch.Generator().manual_seed(0)
    rand_resid = {}
    for l in range(L):
        r = torch.randn(resid_mean[l].shape, generator=gen)
        r *= resid_mean[l].norm() / (r.norm() + 1e-12)
        rand_resid[l] = r

    plan = [
        ("base", None, None, 1.0, None, 1.0, None),
        ("rand_resid_steer", "resid", rand_resid, 1.0, None, 1.0, None),
        ("resid_steer_0.5", "resid", resid_mean, 0.5, None, 1.0, None),
        ("resid_steer_all", "resid", resid_mean, 1.0, None, 1.0, None),
        ("resid_steer_1.5", "resid", resid_mean, 1.5, None, 1.0, None),
        ("resid_steer_q1", "resid", resid_mean, 1.0, range(9, 18), 1.0, None),
        ("static_mod_bias", "mod_bias", mod_mean, 1.0, None, 1.0, None),
        ("full", None, None, 1.0, None, 1.0, lora_req),
        ("full_minus_resid_mean", "resid", resid_mean, 1.0, None, -1.0, lora_req),
        ("cond_only", "mod_bias", mod_mean, 1.0, None, -1.0, lora_req),
    ]

    causal = {}
    for name, kind, vecs, sc, sub, sign, lreq in plan:
        install_vllm_hooks(llm, kind, vecs, scale=sc, layers_subset=sub, sign=sign)
        res, samps = score_vllm_run(llm, ds, items, prompts, 1024, lreq)
        causal[name] = res
        json.dump({"metrics": res, "samples": samps}, open(f"{OUT}/eval/{name}.json", "w"), indent=2)
        print(f"  {name:24s} | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)", flush=True)

    return causal


def main():
    t0 = time.time()
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    ds = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items = list(ds)
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        for it in items
    ]

    # Reuse Step 1 checkpoint evals if already on disk so Step 2 (HF) runs in a clean process BEFORE vLLM
    if os.path.exists(f"{OUT}/eval/ckpt_base.json") and os.path.exists(f"{OUT}/eval/ckpt_step250.json"):
        print("\n=== STEP 1: Reusing saved checkpoint evals from disk ===", flush=True)
        ckpts = {"base": json.load(open(f"{OUT}/eval/ckpt_base.json"))["metrics"]}
        for st in (50, 100, 150, 200, 250):
            p = f"{OUT}/eval/ckpt_step{st}.json"
            if os.path.exists(p):
                ckpts[f"step{st}"] = json.load(open(p))["metrics"]
        best = max([k for k in ckpts if k.startswith("step")], key=lambda k: (ckpts[k]["acc_strict"], int(k[4:])))
        print(f"Best checkpoint (cached): {best} (strict={ckpts[best]['acc_strict']:.3f})", flush=True)
    else:
        ckpts, best = step1_score_checkpoints(ds, items, prompts)
    ext, mod_mean, resid_mean = step2_extract(best, tok, items)
    causal = step3_causal(best, ds, items, prompts, mod_mean, resid_mean)

    summary = {"model": MODEL_ID, "best_ckpt": best, "ckpts": ckpts, "extract": ext, "causal": causal}
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
    print(f"\nALL DONE in {(time.time()-t0)/60:.1f} min -> {OUT}/summary.json", flush=True)


if __name__ == "__main__":
    main()
