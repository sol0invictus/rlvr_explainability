"""Tier 1 Robustness Experiments (crash-safe, separate-process phases to avoid HF/vLLM VRAM contention).

Tasks:
  t1:       Stock Qwen2.5-7B zero-shot OOD transfer on GSM8K (N=500) using MATH-extracted static vectors.
  t2:       Stock Qwen2.5-7B opening-token vs. mid-CoT position ablation of MATH static_mod_bias (N=200).
  t3_prep:  Generate ~180 correct Competition MATH train-split trajectories using Qwen3-4B MATH LoRA (vLLM).
  t3_train: Train matched 100-step SFT LoRA r=8 on Qwen3-4B MATH train-split + extract static vectors & R2 (HF).
  t3_eval:  Evaluate matched SFT LoRA r=8 (full, ModBias, Resid, cond_only) on full MATH-500 N=500 (vLLM).

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/run_tier1_robustness.py --task t1
"""

import argparse
import gc
import json
import math
import os
import re
import statistics
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "constant_nudge", "scripts", "real_math"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "constant_nudge", "scripts", "qwen25_7b"))

import pilot_math as pm
import pilot_qwen25_7b_math as p7

OUT_DIR = os.path.join(ROOT, "experiments", "constant_nudge", "results", "geometry", "tier1_robustness")
Q7_MODEL = "Qwen/Qwen2.5-7B"
Q7_LORA = os.path.join(ROOT, "experiments", "constant_nudge", "results", "qwen25_7b", "math_r8")
Q7_VEC = os.path.join(ROOT, "experiments", "constant_nudge", "results", "qwen25_7b", "pilot_math500", "static_vectors.pt")
Q7_BIAS = os.path.join(ROOT, "experiments", "constant_nudge", "results", "qwen25_7b", "math_bias_rl", "checkpoint-100", "bias_vectors.pt")

Q4_BASE = os.path.join(ROOT, "outputs", "sft_qwen3_4b")
Q4_MATH_LORA = os.path.join(ROOT, "experiments", "constant_nudge", "results", "real_math", "math_r8", "checkpoint-150")
Q4_MATH_VEC = os.path.join(ROOT, "experiments", "constant_nudge", "results", "real_math", "pilot_math500", "static_vectors.pt")

MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]


def mcnemar_exact(rows_a, rows_b):
    n10 = sum(1 for a, b in zip(rows_a, rows_b) if (not a["correct"]) and b["correct"])
    n01 = sum(1 for a, b in zip(rows_a, rows_b) if a["correct"] and (not b["correct"]))
    n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "p_exact": 1.0}
    k = min(n10, n01)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"n10": n10, "n01": n01, "p_exact": min(1.0, p)}


def extract_gsm8k_gold(ans_str):
    m = re.search(r"####\s*(.+)", ans_str)
    if m:
        return m.group(1).strip().replace(",", "")
    return ans_str.strip()


# =====================================================================
# T1: Stock Qwen2.5-7B zero-shot OOD transfer on GSM8K (N=500)
# =====================================================================
def run_t1():
    out_path = os.path.join(OUT_DIR, "t1_qwen25_7b_gsm8k.json")
    if os.path.exists(out_path):
        print("[t1] Already exists, skipping.", flush=True)
        return
    print("\n================ T1: Qwen2.5-7B OOD GSM8K (N=500) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(Q7_MODEL)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items, prompts = [], []
    for i in range(500):
        ex = ds[i]
        items.append({"idx": i, "question": ex["question"], "answer": extract_gsm8k_gold(ex["answer"])})
        msgs = [{"role": "system", "content": p7.SYS_PROMPT}, {"role": "user", "content": ex["question"]}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    sv = torch.load(Q7_VEC, map_location="cpu", weights_only=False)
    resid_mean, mod_mean = sv["resid_mean"], sv["mod_mean"]
    bv = torch.load(Q7_BIAS, map_location="cpu", weights_only=False)["resid_mean"]

    gen_cpu = torch.Generator().manual_seed(0)
    rand_resid = {}
    for l in range(p7.L):
        r = torch.randn(resid_mean[l].shape, generator=gen_cpu)
        r *= resid_mean[l].norm() / (r.norm() + 1e-12)
        rand_resid[l] = r

    from vllm import LLM
    from vllm.lora.request import LoRARequest
    llm = LLM(
        model=Q7_MODEL, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.88, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    lora_req = LoRARequest("q25_7b_math", 1, Q7_LORA)

    plan = [
        ("base", None, None, 1.0, 1.0, None),
        ("rand_resid_steer", "resid", rand_resid, 1.0, 1.0, None),
        ("static_mod_bias", "mod_bias", mod_mean, 1.0, 1.0, None),
        ("bias_rl_step100", "resid", bv, 1.0, 1.0, None),
        ("full_lora", None, None, 1.0, 1.0, lora_req),
        ("cond_only", "mod_bias", mod_mean, 1.0, -1.0, lora_req),
    ]
    res_all, rows_all = {}, {}
    for name, kind, vecs, sc, sign, lreq in plan:
        p7.install_vllm_hooks(llm, kind, vecs, scale=sc, sign=sign)
        m, rows = p7.run_eval(llm, items, prompts, lora_req=lreq)
        res_all[name] = m
        rows_all[name] = rows
        print(f"  [GSM8K 7B] {name:20s} acc={m['acc']:.4f} box={m['boxed_rate']:.3f} cut={m['cutoff_rate']:.3f} chars={m['mean_chars']:.0f} ({m['elapsed_s']}s)", flush=True)

    mc = {"vs_base": {}, "vs_full": {}}
    for name in res_all:
        if name != "base":
            mc["vs_base"][name] = mcnemar_exact(rows_all["base"], rows_all[name])
        if name != "full_lora":
            mc["vs_full"][name] = mcnemar_exact(rows_all["full_lora"], rows_all[name])

    out = {"model": Q7_MODEL, "dataset": "openai/gsm8k", "N": 500, "causal": res_all, "mcnemar": mc}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[t1] Saved {out_path}", flush=True)


# =====================================================================
# T2: Stock Qwen2.5-7B opening-token vs mid-CoT ablation (MATH-500 N=200)
# =====================================================================
def should_apply(mode, is_prefill, gen_step):
    if mode == "all":
        return True
    if mode == "prefill_only":
        return is_prefill
    if mode == "prefill_plus_first_4":
        return is_prefill or (gen_step <= 4)
    if mode == "first_4_gen":
        return (not is_prefill) and (gen_step <= 4)
    if mode == "decode_only":
        return not is_prefill
    if mode == "after_32_gen":
        return (not is_prefill) and (gen_step > 32)
    raise ValueError(mode)


def install_q7_pos_modbias(llm, mod_vecs, mode, state):
    def _setup(model):
        if hasattr(model, "_cn_handles"):
            for h in model._cn_handles:
                h.remove()
        model._cn_handles = []
        if mode is None:
            return
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        def pre_l0(mod, inp):
            positions = inp[0]
            ntok = int(positions.shape[0])
            is_pre = (ntok > state["chunk_n"]) or bool((positions == 0).any().item())
            state["is_prefill"] = is_pre
            if not is_pre:
                state["gen_step"] += 1

        model._cn_handles.append(model.model.layers[0].register_forward_pre_hook(pre_l0))
        for l in range(p7.L):
            layer = model.model.layers[l]
            qkv = torch.cat([mod_vecs[(l, f"self_attn.{k}_proj")] for k in ("q", "k", "v")], dim=0).to(dev, dtype=dtype)
            o = mod_vecs[(l, "self_attn.o_proj")].to(dev, dtype=dtype)
            gu = torch.cat([mod_vecs[(l, f"mlp.{k}_proj")] for k in ("gate", "up")], dim=0).to(dev, dtype=dtype)
            dn = mod_vecs[(l, "mlp.down_proj")].to(dev, dtype=dtype)
            for sub, b in [(layer.self_attn.qkv_proj, qkv), (layer.self_attn.o_proj, o), (layer.mlp.gate_up_proj, gu), (layer.mlp.down_proj, dn)]:
                def mk(b=b):
                    def h(mod, inp, out):
                        if not should_apply(mode, state["is_prefill"], state["gen_step"]):
                            return out
                        return (out[0] + b,) + out[1:] if isinstance(out, tuple) else out + b
                    return h
                model._cn_handles.append(sub.register_forward_hook(mk()))
    llm.apply_model(_setup)


def run_t2():
    out_path = os.path.join(OUT_DIR, "t2_qwen25_7b_pos_ablation.json")
    if os.path.exists(out_path):
        print("[t2] Already exists, skipping.", flush=True)
        return
    print("\n================ T2: Qwen2.5-7B Mid-CoT Position Ablation (MATH N=200) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(Q7_MODEL)
    items, prompts = p7.load_math500(tok, n=200)
    mod_mean = torch.load(Q7_VEC, map_location="cpu", weights_only=False)["mod_mean"]

    from vllm import LLM, SamplingParams
    llm = LLM(
        model=Q7_MODEL, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.88, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999, stop=["<|im_end|>", "<|endoftext|>"])
    chunk_size = 25

    modes = [None, "prefill_only", "prefill_plus_first_4", "first_4_gen", "after_32_gen", "decode_only", "all"]
    results = {}
    for mode in modes:
        tag = "base" if mode is None else mode
        state = {"chunk_n": chunk_size, "is_prefill": True, "gen_step": 0}
        install_q7_pos_modbias(llm, mod_mean, mode, state)
        t0 = time.time()
        all_texts, cut = [], 0
        for s in range(0, len(prompts), chunk_size):
            batch = prompts[s:s + chunk_size]
            state["chunk_n"] = len(batch)
            state["is_prefill"] = True
            state["gen_step"] = 0
            outs = llm.generate(batch, sp, use_tqdm=False)
            for o in outs:
                all_texts.append(o.outputs[0].text)
                cut += int(o.outputs[0].finish_reason == "length")
        acc, box = 0, 0
        for it, t in zip(items, all_texts):
            pred, _ = p7.extract_model_answer(t)
            acc += int(p7.verify_math(pred, it["answer"]))
            box += int("\\boxed{" in t)
        n = len(items)
        results[tag] = {
            "acc": round(acc / n, 4),
            "boxed_rate": round(box / n, 4),
            "cutoff_rate": round(cut / n, 4),
            "mean_chars": round(sum(len(t) for t in all_texts) / n, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"  [pos 7B] {tag:22s} acc={results[tag]['acc']:.4f} box={results[tag]['boxed_rate']:.3f} ({results[tag]['elapsed_s']}s)", flush=True)

    base_a = results["base"]["acc"]
    all_a = results["all"]["acc"]
    denom = max(all_a - base_a, 1e-6)
    rec = {k: round((v["acc"] - base_a) / denom, 3) for k, v in results.items() if k != "base"}
    out = {"model": Q7_MODEL, "N": 200, "results": results, "recovery_frac": rec}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  [pos 7B recovery] {rec}", flush=True)
    print(f"[t2] Saved {out_path}", flush=True)


# =====================================================================
# T3: Matched 100-step SFT LoRA r=8 null on real Competition MATH
# =====================================================================
def run_t3_prep():
    data_path = os.path.join(OUT_DIR, "t3_math_sft_train_data.json")
    if os.path.exists(data_path):
        print("[t3_prep] Already exists, skipping.", flush=True)
        return
    print("\n================ T3 PREP: Collect MATH train-split teacher rollouts ================", flush=True)
    tok = AutoTokenizer.from_pretrained(Q4_BASE)
    ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train").shuffle(seed=42)
    items, prompts = [], []
    for i in range(300):
        ex = ds[i]
        gold = pm.extract_gold_answer(ex["solution"]) if hasattr(pm, "extract_gold_answer") else ex.get("answer", "")
        if not gold:
            # parse last \boxed{...} from solution
            gold, _ = p7.extract_model_answer(ex["solution"])
        msgs = [{"role": "system", "content": pm.SYS_PROMPT}, {"role": "user", "content": ex["problem"]}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        items.append({"idx": i, "gold": gold})

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(
        model=Q4_BASE, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.78, seed=42,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    lora_req = LoRARequest("math_teacher", 1, Q4_MATH_LORA)
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1536, seed=42)
    outs = llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)
    pairs = []
    for it, p, o in zip(items, prompts, outs):
        txt = o.outputs[0].text
        pred, _ = pm.extract_model_answer(txt)
        if it["gold"] and pm.verify_math(pred, it["gold"]):
            pairs.append({"prompt": p, "response": txt})
    with open(data_path, "w") as f:
        json.dump(pairs, f)
    print(f"[t3_prep] Collected {len(pairs)}/300 correct MATH train-split pairs -> {data_path}", flush=True)


def run_t3_train():
    vec_path = os.path.join(OUT_DIR, "t3_math_sft_static_vectors.pt")
    sft_dir = os.path.join(OUT_DIR, "sft_null_math_r8")
    if os.path.exists(vec_path):
        print("[t3_train] Already exists, skipping.", flush=True)
        return
    print("\n================ T3 TRAIN & EXTRACT: 100-step SFT LoRA r=8 on MATH ================", flush=True)
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(Q4_BASE)
    pairs = json.load(open(os.path.join(OUT_DIR, "t3_math_sft_train_data.json")))
    print(f"  Loaded {len(pairs)} train-split MATH pairs", flush=True)

    if not os.path.exists(os.path.join(sft_dir, "adapter_model.safetensors")):
        base_m = AutoModelForCausalLM.from_pretrained(Q4_BASE, torch_dtype=torch.bfloat16, device_map="cuda")
        base_m.gradient_checkpointing_enable()
        lcfg = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_m = get_peft_model(base_m, lcfg)
        peft_m.train()
        opt = torch.optim.AdamW(peft_m.parameters(), lr=5e-5, weight_decay=0.0)
        dev = next(peft_m.parameters()).device
        torch.manual_seed(43)
        t0 = time.time()
        losses = []
        grad_accum = 4
        opt.zero_grad()
        for step in range(100):
            sl = 0.0
            for ga in range(grad_accum):
                ex = pairs[(step * grad_accum + ga) % len(pairs)]
                pi = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
                ri = tok(ex["response"] + tok.eos_token, add_special_tokens=False)["input_ids"][:768]
                ids = torch.tensor([pi + ri], device=dev)
                labels = torch.tensor([[-100] * len(pi) + ri], device=dev)
                loss = peft_m(input_ids=ids, labels=labels).loss / grad_accum
                loss.backward()
                sl += loss.item()
            torch.nn.utils.clip_grad_norm_(peft_m.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            losses.append(sl)
            if (step + 1) % 25 == 0:
                print(f"  [t3 SFT MATH] step {step+1}/100 loss={sum(losses[-25:])/25:.4f} ({time.time()-t0:.1f}s)", flush=True)
        os.makedirs(sft_dir, exist_ok=True)
        peft_m.save_pretrained(sft_dir)
        del peft_m, base_m, opt
        gc.collect()
        torch.cuda.empty_cache()

    # Extract on 24 trajectories (use MATH-500 full_lora_step150 responses[:24] for exact apples-to-apples token stream!)
    items_m, prompts_m = pm.load_math500(tok, n=500)
    math_rows = json.load(open(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math500_full/full_lora_step150.json")))["rows"][:24]
    seqs = []
    for p, r in zip(prompts_m[:24], math_rows):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs.append((pi, ri))

    L = 36
    model = AutoModelForCausalLM.from_pretrained(Q4_BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device

    def load_ad(adir):
        cfg = json.load(open(os.path.join(adir, "adapter_config.json")))
        sc = cfg["lora_alpha"] / cfg["r"]
        out = {}
        with safe_open(os.path.join(adir, "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
            for l in range(L):
                for m in MODS:
                    p = f"base_model.model.model.layers.{l}.{m}"
                    out[(l, m)] = (sf.get_tensor(f"{p}.lora_A.weight").float().to(dev), sf.get_tensor(f"{p}.lora_B.weight").float().to(dev) * sc)
        return out

    ad = load_ad(sft_dir)
    lin = {}
    for l in range(L):
        for m in MODS:
            sub = model.model.layers[l]
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub

    # Module-level R2
    cur_mask = [None]
    mod_sum, mod_sq = {}, {}
    hs = []
    for (l, m), sub in lin.items():
        A, B = ad[(l, m)]
        def mk(l=l, m=m, A=A, B=B):
            def h(mod, inp, out):
                x = inp[0][0][cur_mask[0]].float()
                z = ((x @ A.T) @ B.T).double()
                mod_sum[(l, m)] = z.sum(0) if (l, m) not in mod_sum else mod_sum[(l, m)] + z.sum(0)
                mod_sq[(l, m)] = mod_sq.get((l, m), 0.0) + float((z ** 2).sum().item())
            return h
        hs.append(sub.register_forward_hook(mk()))
    ntok = 0
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur_mask[0] = mask
            ntok += len(ri)
            model(input_ids=ids, use_cache=False)
    for h in hs:
        h.remove()
    mod_mean = {k: (v / ntok).float().cpu() for k, v in mod_sum.items()}
    mod_r2 = round(sum(float((mod_sum[k] ** 2).sum().item()) / ntok for k in mod_sum) / max(sum(mod_sq.values()), 1e-12), 4)

    # Residual-stream block-inc R2
    active = [False]
    ad_h = []
    for (l, m), sub in lin.items():
        A, B = ad[(l, m)]
        def mk_a(A=A, B=B):
            def h(mod, inp, out):
                if not active[0]:
                    return out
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
                cur_inc[l] = (h_out - h_in)[cur_mask[0]].float().clone()
            return h
        blk_h.append(layer.register_forward_hook(mk_b()))
    d_sum = [None] * L
    d_sq = [0.0] * L
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur_mask[0] = mask
            active[0] = False
            model(input_ids=ids, use_cache=False)
            base_inc = [cur_inc[l] for l in range(L)]
            active[0] = True
            model(input_ids=ids, use_cache=False)
            for l in range(L):
                d = (cur_inc[l] - base_inc[l]).double()
                d_sum[l] = d.sum(0) if d_sum[l] is None else d_sum[l] + d.sum(0)
                d_sq[l] += float((d ** 2).sum().item())
    for h in ad_h + blk_h:
        h.remove()

    resid_mean = {l: (d_sum[l] / ntok).float().cpu() for l in range(L)}
    per_layer_r2 = [round(float((d_sum[l] ** 2).sum().item()) / ntok / max(d_sq[l], 1e-12), 4) for l in range(L)]
    resid_r2_pooled = round(sum(float((d_sum[l] ** 2).sum().item()) / ntok for l in range(L)) / max(sum(d_sq), 1e-12), 4)
    resid_r2_unw = round(statistics.mean(per_layer_r2), 4)
    by_q = {f"q{i}": round(statistics.mean(per_layer_r2[i*9:(i+1)*9]), 4) for i in range(4)}

    # Cosine vs GRPO MATH s43 static shift
    grpo_res = torch.load(Q4_MATH_VEC, map_location="cpu", weights_only=False)["resid_mean"]
    cs = [float(torch.dot(resid_mean[l], grpo_res[l].float()) / (resid_mean[l].norm() * grpo_res[l].float().norm() + 1e-12)) for l in range(L)]
    cos_info = {
        "mean": round(statistics.mean(cs), 4),
        "median": round(statistics.median(cs), 4),
        "by_q": {f"q{i}": round(statistics.mean(cs[i*9:(i+1)*9]), 4) for i in range(4)},
    }
    torch.save({
        "mod_mean": mod_mean, "resid_mean": resid_mean,
        "mod_r2": mod_r2, "resid_r2_pooled": resid_r2_pooled,
        "resid_r2_unw": resid_r2_unw, "resid_r2_by_q": by_q,
        "cos_vs_grpo_math_s43": cos_info, "ntok": ntok,
    }, vec_path)
    print(f"[t3_train] mod_R2={mod_r2:.4f} resid_R2={resid_r2_pooled:.4f} (unw={resid_r2_unw:.4f}) cos_vs_GRPO={cos_info['mean']:+.3f} q={cos_info['by_q']}", flush=True)


def run_t3_eval():
    out_path = os.path.join(OUT_DIR, "t3_math500_sft_null.json")
    if os.path.exists(out_path):
        print("[t3_eval] Already exists, skipping.", flush=True)
        return
    print("\n================ T3 EVAL: Matched SFT LoRA on MATH-500 (N=500) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(Q4_BASE)
    items, prompts = pm.load_math500(tok, n=500)
    sv = torch.load(os.path.join(OUT_DIR, "t3_math_sft_static_vectors.pt"), map_location="cpu", weights_only=False)
    sft_dir = os.path.join(OUT_DIR, "sft_null_math_r8")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(
        model=Q4_BASE, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.78, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    lora_sft = LoRARequest("math_sft_null", 1, sft_dir)
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1536, seed=9999)

    def install_q4(kind, vecs, sign=1.0):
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
                for l in range(36):
                    v = (vecs[l] * sign).to(dev, dtype=dtype)
                    def mk(v=v):
                        def h(mod, inp, out):
                            return (out[0] + v,) + out[1:] if isinstance(out, tuple) else out + v
                        return h
                    model._cn_handles.append(model.model.layers[l].register_forward_hook(mk()))
            elif kind == "mod_bias":
                for l in range(36):
                    layer = model.model.layers[l]
                    qkv = (torch.cat([vecs[(l, f"self_attn.{k}_proj")] for k in ("q", "k", "v")], dim=0) * sign).to(dev, dtype=dtype)
                    o = (vecs[(l, "self_attn.o_proj")] * sign).to(dev, dtype=dtype)
                    gu = (torch.cat([vecs[(l, f"mlp.{k}_proj")] for k in ("gate", "up")], dim=0) * sign).to(dev, dtype=dtype)
                    dn = (vecs[(l, "mlp.down_proj")] * sign).to(dev, dtype=dtype)
                    for sub, b in [(layer.self_attn.qkv_proj, qkv), (layer.self_attn.o_proj, o), (layer.mlp.gate_up_proj, gu), (layer.mlp.down_proj, dn)]:
                        def mk(b=b):
                            def h(mod, inp, out):
                                return (out[0] + b,) + out[1:] if isinstance(out, tuple) else out + b
                            return h
                        model._cn_handles.append(sub.register_forward_hook(mk()))
        llm.apply_model(_setup)

    plan = [
        ("full_sft_lora", None, None, 1.0, lora_sft),
        ("sft_static_mod_bias", "mod_bias", sv["mod_mean"], 1.0, None),
        ("sft_resid_steer_all", "resid", sv["resid_mean"], 1.0, None),
        ("sft_cond_only", "mod_bias", sv["mod_mean"], -1.0, lora_sft),
    ]
    base_rows = json.load(open(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math500_full/base.json")))["rows"]
    causal, mc = {}, {}
    for name, kind, vecs, sign, lreq in plan:
        install_q4(kind, vecs, sign=sign)
        t0 = time.time()
        outs = llm.generate(prompts, sp, lora_request=lreq, use_tqdm=False)
        rows, acc, cut = [], 0, 0
        for it, o in zip(items, outs):
            txt = o.outputs[0].text
            pred, _ = pm.extract_model_answer(txt)
            ok = bool(pm.verify_math(pred, it["answer"]))
            acc += int(ok)
            cut += int(o.outputs[0].finish_reason == "length")
            rows.append({"idx": it["idx"], "correct": ok})
        n = len(items)
        causal[name] = {
            "acc": round(acc / n, 4),
            "cutoff_rate": round(cut / n, 4),
            "mean_chars": round(sum(len(o.outputs[0].text) for o in outs) / n, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        mc[name] = mcnemar_exact(base_rows, rows)
        print(f"  [SFT MATH N=500] {name:22s} acc={causal[name]['acc']:.4f} p_vs_base={mc[name]['p_exact']:.2e} ({causal[name]['elapsed_s']}s)", flush=True)

    out = {
        "N": 500,
        "ntok": sv["ntok"],
        "mod_r2": sv["mod_r2"],
        "resid_r2_pooled": sv["resid_r2_pooled"],
        "resid_r2_unw": sv["resid_r2_unw"],
        "resid_r2_by_q": sv["resid_r2_by_q"],
        "cos_vs_grpo_math_s43": sv["cos_vs_grpo_math_s43"],
        "causal": causal,
        "mcnemar_vs_base": mc,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[t3_eval] Saved {out_path}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["t1", "t2", "t3_prep", "t3_train", "t3_eval"])
    args = ap.parse_args()
    {"t1": run_t1, "t2": run_t2, "t3_prep": run_t3_prep, "t3_train": run_t3_train, "t3_eval": run_t3_eval}[args.task]()


if __name__ == "__main__":
    main()
