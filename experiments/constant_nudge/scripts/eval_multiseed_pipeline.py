"""Evaluate and extract static decompositions across multi-seed runs (seeds 42, 43, 44).

Supports:
  --task leg_counting   (evaluates LoRA r=8 + extracted static + Bias-RL for seeds 42, 43, 44 on N=200)
  --task basic_arithmetic (evaluates Bias-RL for seeds 42, 43, 44 on N=200)
  --task math500        (evaluates LoRA r=8 + extracted static + Bias-RL for seeds 42, 43, 44 on full N=500)
"""

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import numpy as np
import reasoning_gym
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)

sys.path.insert(0, os.path.join(HERE, "real_math"))
import pilot_math as pm

BASE_MODEL = "outputs/sft_qwen3_4b"
OUT = "experiments/constant_nudge/results/geometry/multiseed"
MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
L = 36


def mean_sd(vals):
    a = np.array(vals, dtype=float)
    return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4), "values": [round(float(x), 4) for x in vals]}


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


def extract_lora_static(adapter_dir, tok, prompts, responses, out_pt):
    if os.path.exists(out_pt):
        return torch.load(out_pt, map_location="cpu", weights_only=False)
    seqs = []
    for p, r in zip(prompts[:24], responses[:24]):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r, add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs.append((pi, ri))
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    ad = load_adapter(adapter_dir, dev)

    lin = {}
    for l in range(L):
        layer = model.model.layers[l]
        for m in MODS:
            sub = layer
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub

    cur = {"mask": None}
    mod_sum, mod_sq = {}, {}
    handles = []
    for (l, m), sub in lin.items():
        def mk(l=l, m=m):
            def h(mod, inp, out):
                x = inp[0][0][cur["mask"]].float()
                A, B = ad[(l, m)]
                z = ((x @ A.T) @ B.T).double()
                s = z.sum(0)
                mod_sum[(l, m)] = s if (l, m) not in mod_sum else mod_sum[(l, m)] + s
                mod_sq[(l, m)] = mod_sq.get((l, m), 0.0) + float((z ** 2).sum().item())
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

    mod_mean = {k: (v / ntok).float().cpu() for k, v in mod_sum.items()}
    mod_r2 = round(sum(float((mod_sum[k] ** 2).sum().item()) / ntok for k in mod_sum) / max(sum(mod_sq.values()), 1e-12), 4)

    active = {"on": False}
    ad_h = []
    for (l, m), sub in lin.items():
        def mk_a(l=l, m=m):
            def h(mod, inp, out):
                if not active["on"]:
                    return out
                A, B = ad[(l, m)]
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

    d_sum = [None] * L
    d_sq = [0.0] * L
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            active["on"] = False
            model(input_ids=ids, use_cache=False)
            base_inc = [cur_inc[l] for l in range(L)]
            active["on"] = True
            model(input_ids=ids, use_cache=False)
            for l in range(L):
                d = (cur_inc[l] - base_inc[l]).double()
                d_sum[l] = d.sum(0) if d_sum[l] is None else d_sum[l] + d.sum(0)
                d_sq[l] += float((d ** 2).sum().item())
    for h in ad_h + blk_h:
        h.remove()

    resid_mean = {l: (d_sum[l] / ntok).float().cpu() for l in range(L)}
    resid_r2 = round(sum(float((d_sum[l] ** 2).sum().item()) / ntok for l in range(L)) / max(sum(d_sq), 1e-12), 4)
    obj = {"mod_mean": mod_mean, "resid_mean": resid_mean, "mod_r2": mod_r2, "resid_r2": resid_r2, "ntok": ntok}
    torch.save(obj, out_pt)
    del model, ad
    gc.collect()
    torch.cuda.empty_cache()
    return obj


def run_rg_task(task, seeds, max_tokens=1024):
    os.makedirs(f"{OUT}/{task}", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    ds = reasoning_gym.create_dataset(task, size=200, seed=9999)
    items = list(ds)
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT},
             {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        for it in items
    ]

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=max_tokens, seed=9999)

    def eval_one(llm, kind, vecs, sign=1.0, lreq=None):
        pm.install_vllm_hooks(llm, kind, vecs, scale=1.0, sign=sign)
        outs = llm.generate(prompts, sp, lora_request=lreq, use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        m, rows = elv.score(task, ds, items, texts)
        m["cutoff_rate"] = round(sum(1 for o in outs if o.outputs[0].finish_reason == "length") / len(outs), 4)
        m["mean_chars"] = round(sum(len(t) for t in texts) / len(texts), 1)
        return m, rows

    res = {"task": task, "N": 200, "seeds": {}}

    # Step A: Evaluate Bias-RL across all seeds (and LoRA full for seeds with LoRA)
    lora_dirs = {}
    if task == "leg_counting":
        lora_dirs = {
            42: "experiments/constant_nudge/results/leg_counting_clean/r8_s42",
            43: "experiments/constant_nudge/results/leg_counting_clean/r8/checkpoint-150",
            44: "experiments/constant_nudge/results/leg_counting_clean/r8_s44",
        }
    bias_dirs = {
        42: f"experiments/constant_nudge/results/bias_rl/{task}_clean_s42",
        43: f"experiments/constant_nudge/results/bias_rl/{task}_clean",
        44: f"experiments/constant_nudge/results/bias_rl/{task}_clean_s44",
    }

    # First generate LoRA responses for seeds needing extraction
    if lora_dirs:
        need_resp = [s for s in seeds if os.path.exists(lora_dirs[s]) and not os.path.exists(f"{OUT}/{task}/s{s}_static_vectors.pt")]
        if need_resp:
            llm = LLM(model=BASE_MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.75,
                      seed=9999, enable_lora=True, max_lora_rank=16, enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True)
            for idx, s in enumerate(need_resp, 1):
                m, rows = eval_one(llm, None, None, lreq=LoRARequest(f"l_{s}", idx, lora_dirs[s]))
                with open(f"{OUT}/{task}/s{s}_full_lora.json", "w") as f:
                    json.dump({"metrics": m, "samples": rows}, f)
                print(f"  [{task} s{s}] full_lora={m['acc']:.4f}", flush=True)
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            for s in need_resp:
                with open(f"{OUT}/{task}/s{s}_full_lora.json") as f:
                    rows = json.load(f)["samples"]
                sv = extract_lora_static(lora_dirs[s], tok, prompts, [r["response"] for r in rows], f"{OUT}/{task}/s{s}_static_vectors.pt")
                print(f"  [{task} s{s}] extracted mod_R2={sv['mod_r2']:.4f} resid_R2={sv['resid_r2']:.4f}", flush=True)

    # Single vLLM pass for all Bias-RL & LoRA static causal evals
    llm = LLM(model=BASE_MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.75,
              seed=9999, enable_lora=True, max_lora_rank=16, enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True)

    for idx, s in enumerate(seeds, 1):
        s_out = {}
        # Bias-RL final (step 250)
        bp = f"{bias_dirs[s]}/bias_vectors.pt"
        if os.path.exists(bp):
            bv = torch.load(bp, map_location="cpu", weights_only=False)["resid_mean"]
            cp = f"{OUT}/{task}/s{s}_bias_rl.json"
            if os.path.exists(cp):
                m = json.load(open(cp))["metrics"]
            else:
                m, rows = eval_one(llm, "resid", bv, sign=1.0)
                with open(cp, "w") as f:
                    json.dump({"metrics": m, "samples": rows}, f)
            s_out["bias_rl"] = m
            print(f"  [{task} s{s}] bias_rl={m['acc']:.4f} strict={m['acc_strict']:.4f}", flush=True)

        if s in lora_dirs and os.path.exists(f"{OUT}/{task}/s{s}_static_vectors.pt"):
            sv = torch.load(f"{OUT}/{task}/s{s}_static_vectors.pt", map_location="cpu", weights_only=False)
            s_out["mod_r2"] = sv["mod_r2"]
            s_out["resid_r2"] = sv["resid_r2"]
            lreq = LoRARequest(f"lr_{s}", idx + 10, lora_dirs[s])
            for name, kind, vecs, sign, lrq in [
                ("full_lora", None, None, 1.0, lreq),
                ("resid_steer_all", "resid", sv["resid_mean"], 1.0, None),
                ("static_mod_bias", "mod_bias", sv["mod_mean"], 1.0, None),
                ("full_minus_resid", "resid", sv["resid_mean"], -1.0, lreq),
            ]:
                cp = f"{OUT}/{task}/s{s}_{name}.json"
                if os.path.exists(cp):
                    m = json.load(open(cp))["metrics"]
                else:
                    m, rows = eval_one(llm, kind, vecs, sign=sign, lreq=lrq)
                    with open(cp, "w") as f:
                        json.dump({"metrics": m, "samples": rows}, f)
                s_out[name] = m
                print(f"  [{task} s{s}] {name:18s}={m['acc']:.4f} strict={m['acc_strict']:.4f}", flush=True)
        res["seeds"][str(s)] = s_out

    # Aggregate mean +/- sd
    agg = {}
    for metric_key in ("bias_rl", "full_lora", "resid_steer_all", "static_mod_bias", "full_minus_resid"):
        vals = [res["seeds"][str(s)][metric_key]["acc"] for s in seeds if metric_key in res["seeds"].get(str(s), {})]
        if vals:
            agg[metric_key] = mean_sd(vals)
    for r2_key in ("mod_r2", "resid_r2"):
        vals = [res["seeds"][str(s)][r2_key] for s in seeds if r2_key in res["seeds"].get(str(s), {})]
        if vals:
            agg[r2_key] = mean_sd(vals)
    res["aggregate"] = agg
    with open(f"{OUT}/{task}/summary.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n=== {task} MULTI-SEED AGGREGATE ===", flush=True)
    for k, v in agg.items():
        print(f"  {k:18s}: {v['mean']:.4f} +/- {v['sd']:.4f}  ({v['values']})", flush=True)


def run_math500(seeds):
    os.makedirs(f"{OUT}/math500", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    items, prompts = pm.load_math500(tok, n=500)
    lora_dirs = {
        42: "experiments/constant_nudge/results/real_math/math_r8_s42",
        43: "experiments/constant_nudge/results/real_math/math_r8/checkpoint-150",
        44: "experiments/constant_nudge/results/real_math/math_r8_s44",
    }
    bias_dirs = {
        42: "experiments/constant_nudge/results/real_math/math_bias_rl_s42",
        43: "experiments/constant_nudge/results/real_math/math_bias_rl/checkpoint-150",
        44: "experiments/constant_nudge/results/real_math/math_bias_rl_s44",
    }

    from vllm import LLM
    from vllm.lora.request import LoRARequest

    # Extract static vectors for new seeds (42, 44)
    need = [s for s in seeds if os.path.exists(lora_dirs[s]) and not os.path.exists(f"{OUT}/math500/s{s}_static_vectors.pt")]
    if need:
        llm = LLM(model=BASE_MODEL, dtype="bfloat16", max_model_len=2560, gpu_memory_utilization=0.78,
                  seed=9999, enable_lora=True, max_lora_rank=16, enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True)
        for idx, s in enumerate(need, 1):
            m, rows = pm.run_vllm_eval(llm, items, prompts, max_tokens=1536, lora_req=LoRARequest(f"ml_{s}", idx, lora_dirs[s]))
            with open(f"{OUT}/math500/s{s}_full_lora.json", "w") as f:
                json.dump({**m, "rows": rows}, f)
            print(f"  [MATH-500 s{s}] full_lora={m['acc']:.4f}", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        for s in need:
            rows = json.load(open(f"{OUT}/math500/s{s}_full_lora.json"))["rows"]
            sv = extract_lora_static(lora_dirs[s], tok, prompts, [r["response"] for r in rows], f"{OUT}/math500/s{s}_static_vectors.pt")
            print(f"  [MATH-500 s{s}] extracted mod_R2={sv['mod_r2']:.4f} resid_R2={sv['resid_r2']:.4f}", flush=True)

    llm = LLM(model=BASE_MODEL, dtype="bfloat16", max_model_len=2560, gpu_memory_utilization=0.78,
              seed=9999, enable_lora=True, max_lora_rank=16, enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True)

    res = {"task": "math500", "N": 500, "seeds": {}}
    for idx, s in enumerate(seeds, 1):
        s_out = {}
        # Reuse seed 43 N=500 full results if present
        if s == 43 and os.path.exists("experiments/constant_nudge/results/real_math/math500_full/summary.json"):
            s43 = json.load(open("experiments/constant_nudge/results/real_math/math500_full/summary.json"))["conditions"]
            s_out["full_lora"] = s43["full_lora_step150"]
            s_out["resid_steer_all"] = s43["resid_steer_all"]
            s_out["static_mod_bias"] = s43["static_mod_bias"]
            s_out["bias_rl"] = s43["bias_rl_step150"]
            s_out["mod_r2"] = 0.7661
            s_out["resid_r2"] = 0.1487
            res["seeds"]["43"] = s_out
            continue

        bp = f"{bias_dirs[s]}/bias_vectors.pt"
        if os.path.exists(bp):
            bv = torch.load(bp, map_location="cpu", weights_only=False)["resid_mean"]
            cp = f"{OUT}/math500/s{s}_bias_rl.json"
            if os.path.exists(cp):
                d = json.load(open(cp))
                m = {k: v for k, v in d.items() if k != "rows"}
            else:
                pm.install_vllm_hooks(llm, "resid", bv, scale=1.0, sign=1.0)
                m, rows = pm.run_vllm_eval(llm, items, prompts, max_tokens=1536)
                with open(cp, "w") as f:
                    json.dump({**m, "rows": rows}, f)
            s_out["bias_rl"] = m
            print(f"  [MATH-500 s{s}] bias_rl={m['acc']:.4f} strict={m['acc_strict']:.4f}", flush=True)

        sv_p = f"{OUT}/math500/s{s}_static_vectors.pt"
        if os.path.exists(sv_p):
            sv = torch.load(sv_p, map_location="cpu", weights_only=False)
            s_out["mod_r2"] = sv["mod_r2"]
            s_out["resid_r2"] = sv["resid_r2"]
            for name, kind, vecs in [
                ("resid_steer_all", "resid", sv["resid_mean"]),
                ("static_mod_bias", "mod_bias", sv["mod_mean"]),
            ]:
                cp = f"{OUT}/math500/s{s}_{name}.json"
                if os.path.exists(cp):
                    d = json.load(open(cp))
                    m = {k: v for k, v in d.items() if k != "rows"}
                else:
                    pm.install_vllm_hooks(llm, kind, vecs, scale=1.0, sign=1.0)
                    m, rows = pm.run_vllm_eval(llm, items, prompts, max_tokens=1536)
                    with open(cp, "w") as f:
                        json.dump({**m, "rows": rows}, f)
                s_out[name] = m
                print(f"  [MATH-500 s{s}] {name:18s}={m['acc']:.4f} strict={m['acc_strict']:.4f}", flush=True)
            if os.path.exists(f"{OUT}/math500/s{s}_full_lora.json"):
                d = json.load(open(f"{OUT}/math500/s{s}_full_lora.json"))
                s_out["full_lora"] = {k: v for k, v in d.items() if k != "rows"}
        res["seeds"][str(s)] = s_out

    agg = {}
    for metric_key in ("bias_rl", "full_lora", "resid_steer_all", "static_mod_bias"):
        vals = [res["seeds"][str(s)][metric_key]["acc"] for s in seeds if metric_key in res["seeds"].get(str(s), {})]
        if vals:
            agg[metric_key] = mean_sd(vals)
    for r2_key in ("mod_r2", "resid_r2"):
        vals = [res["seeds"][str(s)][r2_key] for s in seeds if r2_key in res["seeds"].get(str(s), {})]
        if vals:
            agg[r2_key] = mean_sd(vals)
    res["aggregate"] = agg
    with open(f"{OUT}/math500/summary.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== MATH-500 (N=500) MULTI-SEED AGGREGATE ===", flush=True)
    for k, v in agg.items():
        print(f"  {k:18s}: {v['mean']:.4f} +/- {v['sd']:.4f}  ({v['values']})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["leg_counting", "basic_arithmetic", "math500"], required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()
    if args.task == "math500":
        run_math500(args.seeds)
    else:
        run_rg_task(args.task, args.seeds)


if __name__ == "__main__":
    main()
