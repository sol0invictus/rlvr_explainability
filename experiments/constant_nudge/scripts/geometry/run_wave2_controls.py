"""Wave 2 Fast Controls addressing post-v3 review concerns (crash-safe, resumable).

Controls:
  ctrl1: Norm-matched random vector subtraction from fine-tuned models (Full - rand)
         across 4B Full-FT basic_arithmetic, MATH-500 (N=500), leg_counting, countdown.
  ctrl2: Compare RL static vector against (stock Qwen3-4B - SFT Qwen3-4B) activation shift
         (cosine alignment + causal steering test on leg_counting & basic_arithmetic).
  ctrl3: Double-counting check: compare actual per-layer mean activations of
         (Base + resid_steer) and (Base + ModBias) against Full RL on leg_counting & MATH-500.
  ctrl4: Prompting control on stock SmolLM3-3B leg_counting (explicit running-sum instruction
         and 2-shot running-sum demonstration) to test latent template availability.
  ctrl5: Matched trained-update null: 100-step SFT LoRA r=8 on leg_counting (same rank/modules/
         optimizer as GRPO LoRA), extracting mod_R2, resid_R2, RMS-normalized resid_R2, and
         causal static recovery.

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/run_wave2_controls.py
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/run_wave2_controls.py --only ctrl1,ctrl2
"""

import argparse
import gc
import importlib.util
import json
import math
import os
import statistics
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import reasoning_gym
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "constant_nudge", "scripts", "real_math"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "constant_nudge", "scripts", "geometry"))

_spec = importlib.util.spec_from_file_location(
    "elv", os.path.join(ROOT, "experiments", "countdown_lora", "rank_sweep", "eval_lora_vllm.py")
)
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)

import pilot_math as pm

OUT_DIR = os.path.join(ROOT, "experiments", "constant_nudge", "results", "geometry", "wave2_controls")
SFT_BASE = os.path.join(ROOT, "outputs", "sft_qwen3_4b")
FULLFT_ARITH = os.path.join(ROOT, "outputs", "fullft_arith_nolp")
STOCK_QWEN = "Qwen/Qwen3-4B"
STOCK_QWEN_INST = "Qwen/Qwen3-4B-Instruct-2507"
SMOLLM3 = "HuggingFaceTB/SmolLM3-3B"

MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
L_QWEN = 36


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def mcnemar_exact(correct_a, correct_b):
    n10 = sum(1 for a, b in zip(correct_a, correct_b) if (not a) and b)
    n01 = sum(1 for a, b in zip(correct_a, correct_b) if a and (not b))
    n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "p_exact": 1.0}
    k = min(n10, n01)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"n10": n10, "n01": n01, "p_exact": min(1.0, p)}


def extract_bool_list(json_path):
    d = json.load(open(json_path))
    rows = d.get("samples", d.get("rows", []))
    out = []
    for r in rows:
        if "correct" in r:
            out.append(bool(r["correct"]))
        elif "score" in r:
            out.append(float(r["score"]) >= 0.5)
        elif "reward" in r:
            out.append(float(r["reward"]) >= 0.5)
        else:
            out.append(False)
    return out


def make_rand_like(vecs_dict_or_tensor, seed=12345):
    gen = torch.Generator().manual_seed(seed)
    out = {}
    if isinstance(vecs_dict_or_tensor, torch.Tensor):
        for l in range(vecs_dict_or_tensor.shape[0]):
            v = vecs_dict_or_tensor[l].float()
            r = torch.randn(v.shape, generator=gen)
            r *= v.norm() / (r.norm() + 1e-12)
            out[l] = r
    else:
        for l, v in sorted(vecs_dict_or_tensor.items()):
            v = v.float()
            r = torch.randn(v.shape, generator=gen)
            r *= v.norm() / (r.norm() + 1e-12)
            out[l] = r
    return out


def install_vllm_resid_hooks(llm, vecs, sign=1.0, scale=1.0):
    def _setup(model):
        if hasattr(model, "_w2_handles"):
            for h in model._w2_handles:
                h.remove()
        model._w2_handles = []
        if vecs is None:
            return
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        for l, v_cpu in sorted(vecs.items()):
            v = (v_cpu.float() * (sign * scale)).to(dev, dtype=dtype)
            def mk(v=v):
                def h(mod, inp, out):
                    if isinstance(out, tuple):
                        return (out[0] + v,) + out[1:]
                    return out + v
                return h
            model._w2_handles.append(model.model.layers[l].register_forward_hook(mk()))
    llm.apply_model(_setup)


def score_rg_outputs(task, ds, items, outs):
    texts = [o.outputs[0].text for o in outs]
    m, rows = elv.score(task, ds, items, texts)
    n = len(items)
    cut = sum(int(o.outputs[0].finish_reason == "length") for o in outs)
    return {
        "acc": round(m["acc"], 4),
        "acc_strict": round(m["acc_strict"], 4),
        "format_rate": round(m["format_rate"], 4),
        "cutoff_rate": round(cut / n, 4),
        "mean_chars": round(sum(len(t) for t in texts) / n, 1),
        "n": n,
    }, rows


def score_math_outputs(items, outs):
    rows = []
    acc = 0
    fmt = 0
    cut = 0
    for it, o in zip(items, outs):
        txt = o.outputs[0].text
        pred, has_tag = pm.extract_model_answer(txt)
        ok = bool(pm.verify_math(pred, it["answer"]))
        acc += int(ok)
        fmt += int(has_tag)
        cut += int(o.outputs[0].finish_reason == "length")
        rows.append({"idx": it["idx"], "correct": ok, "extracted": pred, "gold": it["answer"], "chars": len(txt)})
    n = len(items)
    return {
        "acc": round(acc / n, 4),
        "format_rate": round(fmt / n, 4),
        "cutoff_rate": round(cut / n, 4),
        "mean_chars": round(sum(r["chars"] for r in rows) / n, 1),
        "n": n,
    }, rows


# =====================================================================
# CONTROL 1: Full - rand (norm-matched random subtraction from RL model)
# =====================================================================
def run_ctrl1():
    out_path = os.path.join(OUT_DIR, "ctrl1_full_minus_rand.json")
    if os.path.exists(out_path):
        print("[ctrl1] Already exists, skipping.", flush=True)
        return
    print("\n================ CTRL 1: Full - rand ================", flush=True)
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(SFT_BASE)
    results = {}

    # --- 1A. 4B Full-FT basic_arithmetic (N=200) ---
    sv_ar = torch.load(
        os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_fullft_arith/static_vectors.pt"),
        map_location="cpu", weights_only=False,
    )["resid_mean"]
    rand_ar = make_rand_like(sv_ar, seed=101)
    ds_ar = reasoning_gym.create_dataset("basic_arithmetic", size=200, seed=9999)
    items_ar = [ds_ar[i] for i in range(200)]
    prompts_ar = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_ar
    ]
    llm = LLM(
        model=FULLFT_ARITH, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False,
        disable_log_stats=True, seed=9999,
    )
    install_vllm_resid_hooks(llm, rand_ar, sign=-1.0, scale=1.0)
    sp = SamplingParams(temperature=0.1, max_tokens=1024, seed=9999)
    t0 = time.time()
    outs = llm.generate(prompts_ar, sp, use_tqdm=False)
    m_ar, rows_ar = score_rg_outputs("basic_arithmetic", ds_ar, items_ar, outs)
    m_ar["elapsed_s"] = round(time.time() - t0, 1)
    full_bool = extract_bool_list(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_fullft_arith/eval/full_ft.json"))
    minus_bool = extract_bool_list(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_fullft_arith/eval/full_minus_resid_mean.json"))
    rand_bool = [r["correct"] for r in rows_ar]
    m_ar["ref_full_acc"] = round(sum(full_bool) / len(full_bool), 4)
    m_ar["ref_full_minus_static_acc"] = round(sum(minus_bool) / len(minus_bool), 4)
    m_ar["mcnemar_full_vs_full_minus_rand"] = mcnemar_exact(full_bool, rand_bool)
    m_ar["mcnemar_static_sub_vs_rand_sub"] = mcnemar_exact(minus_bool, rand_bool)
    results["basic_arithmetic_fullft"] = m_ar
    print(f"  [arith Full-FT] full={m_ar['ref_full_acc']:.3f} | full-rand={m_ar['acc']:.3f} | full-36v={m_ar['ref_full_minus_static_acc']:.3f} | p(sub_static vs sub_rand)={m_ar['mcnemar_static_sub_vs_rand_sub']['p_exact']:.2e}", flush=True)
    del llm
    cleanup_gpu()

    # --- 1B. LoRA tasks on SFT_BASE: MATH-500 (N=500), leg_counting s43 (N=200), countdown r8 (N=100) ---
    llm = LLM(
        model=SFT_BASE, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.78, enforce_eager=True, enable_prefix_caching=False,
        enable_lora=True, max_lora_rank=16, disable_log_stats=True, seed=9999,
    )

    # MATH-500 (N=500, step150 matching eval_math500_full.py)
    sv_m = torch.load(
        os.path.join(ROOT, "experiments/constant_nudge/results/real_math/pilot_math500/static_vectors.pt"),
        map_location="cpu", weights_only=False,
    )["resid_mean"]
    rand_m = make_rand_like(sv_m, seed=102)
    items_m, prompts_m = pm.load_math500(tok, n=500)
    lora_m = LoRARequest("math_s150", 1, os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math_r8/checkpoint-150"))
    install_vllm_resid_hooks(llm, rand_m, sign=-1.0, scale=1.0)
    sp_m = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1536, seed=9999)
    t0 = time.time()
    outs_m = llm.generate(prompts_m, sp_m, lora_request=lora_m, use_tqdm=False)
    m_math, rows_m = score_math_outputs(items_m, outs_m)
    m_math["elapsed_s"] = round(time.time() - t0, 1)
    full_m_b = extract_bool_list(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math500_full/full_lora_step150.json"))
    sub_m_b = extract_bool_list(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math500_full/full_minus_resid_mean.json"))
    rand_m_b = [r["correct"] for r in rows_m]
    m_math["ref_full_acc"] = round(sum(full_m_b) / len(full_m_b), 4)
    m_math["ref_full_minus_static_acc"] = round(sum(sub_m_b) / len(sub_m_b), 4)
    m_math["mcnemar_full_vs_full_minus_rand"] = mcnemar_exact(full_m_b, rand_m_b)
    m_math["mcnemar_static_sub_vs_rand_sub"] = mcnemar_exact(sub_m_b, rand_m_b)
    results["math500_s43"] = m_math
    print(f"  [MATH-500 s43] full={m_math['ref_full_acc']:.3f} | full-rand={m_math['acc']:.3f} | full-36v={m_math['ref_full_minus_static_acc']:.3f} | p(sub_static vs sub_rand)={m_math['mcnemar_static_sub_vs_rand_sub']['p_exact']:.2e}", flush=True)

    # leg_counting s43 (N=200, final r8 matching multiseed s43)
    sv_l = torch.load(
        os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_static_vectors.pt"),
        map_location="cpu", weights_only=False,
    )["resid_mean"]
    rand_l = make_rand_like(sv_l, seed=103)
    ds_l = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items_l = [ds_l[i] for i in range(200)]
    prompts_l = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_l
    ]
    lora_l = LoRARequest("leg_s43", 2, os.path.join(ROOT, "experiments/constant_nudge/results/leg_counting_clean/r8"))
    install_vllm_resid_hooks(llm, rand_l, sign=-1.0, scale=1.0)
    sp_l = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999)
    t0 = time.time()
    outs_l = llm.generate(prompts_l, sp_l, lora_request=lora_l, use_tqdm=False)
    m_leg, rows_l = score_rg_outputs("leg_counting", ds_l, items_l, outs_l)
    m_leg["elapsed_s"] = round(time.time() - t0, 1)
    full_l_b = extract_bool_list(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_full_lora.json"))
    sub_l_b = extract_bool_list(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_full_minus_resid.json"))
    rand_l_b = [r["correct"] for r in rows_l]
    m_leg["ref_full_acc"] = round(sum(full_l_b) / len(full_l_b), 4)
    m_leg["ref_full_minus_static_acc"] = round(sum(sub_l_b) / len(sub_l_b), 4)
    m_leg["mcnemar_full_vs_full_minus_rand"] = mcnemar_exact(full_l_b, rand_l_b)
    m_leg["mcnemar_static_sub_vs_rand_sub"] = mcnemar_exact(sub_l_b, rand_l_b)
    results["leg_counting_s43"] = m_leg
    print(f"  [leg s43] full={m_leg['ref_full_acc']:.3f} | full-rand={m_leg['acc']:.3f} | full-36v={m_leg['ref_full_minus_static_acc']:.3f} | p(sub_static vs sub_rand)={m_leg['mcnemar_static_sub_vs_rand_sub']['p_exact']:.2e}", flush=True)

    # countdown r8 (N=100, matching pilot_static_cond)
    sv_c = torch.load(
        os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_static_cond/static_vectors.pt"),
        map_location="cpu", weights_only=False,
    )["resid_mean"]["countdown_r8|countdown"]
    rand_c = make_rand_like(sv_c, seed=104)
    ds_c = reasoning_gym.create_dataset("countdown", size=100, seed=9999, **elv.TASK_PARAMS.get("countdown", {}))
    items_c = [ds_c[i] for i in range(100)]
    prompts_c = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_c
    ]
    lora_c = LoRARequest("cnt_r8", 3, os.path.join(ROOT, "experiments/countdown_lora/results/sft_rank_sweep/r8"))
    install_vllm_resid_hooks(llm, rand_c, sign=-1.0, scale=1.0)
    sp_c = SamplingParams(temperature=0.1, max_tokens=1536, seed=9999)
    t0 = time.time()
    outs_c = llm.generate(prompts_c, sp_c, lora_request=lora_c, use_tqdm=False)
    m_cnt, rows_c = score_rg_outputs("countdown", ds_c, items_c, outs_c)
    m_cnt["elapsed_s"] = round(time.time() - t0, 1)
    full_c_b = extract_bool_list(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_static_cond/eval/countdown__full_r8.json"))
    sub_c_b = extract_bool_list(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_static_cond/eval/countdown__full_minus_resid_mean.json"))
    rand_c_b = [r["correct"] for r in rows_c]
    m_cnt["ref_full_acc"] = round(sum(full_c_b) / len(full_c_b), 4)
    m_cnt["ref_full_minus_static_acc"] = round(sum(sub_c_b) / len(sub_c_b), 4)
    m_cnt["mcnemar_full_vs_full_minus_rand"] = mcnemar_exact(full_c_b, rand_c_b)
    m_cnt["mcnemar_static_sub_vs_rand_sub"] = mcnemar_exact(sub_c_b, rand_c_b)
    results["countdown_r8"] = m_cnt
    print(f"  [countdown r8] full={m_cnt['ref_full_acc']:.3f} | full-rand={m_cnt['acc']:.3f} | full-36v={m_cnt['ref_full_minus_static_acc']:.3f} | p(sub_static vs sub_rand)={m_cnt['mcnemar_static_sub_vs_rand_sub']['p_exact']:.2e}", flush=True)

    del llm
    cleanup_gpu()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[ctrl1] Saved {out_path}", flush=True)


# =====================================================================
# CONTROL 2: Compare RL static vector vs (stock Qwen3-4B - SFT Qwen3-4B)
# =====================================================================
def extract_block_inc_means(model_id_or_path, seqs):
    m = AutoModelForCausalLM.from_pretrained(model_id_or_path, torch_dtype=torch.bfloat16, device_map="cuda")
    m.eval()
    dev = next(m.parameters()).device
    cur_mask = [None]
    sums = [None] * L_QWEN
    handles = []
    for l, layer in enumerate(m.model.layers):
        def mk(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                inc = (h_out - h_in)[cur_mask[0]].double().sum(0)
                sums[l] = inc if sums[l] is None else sums[l] + inc
            return h
        handles.append(layer.register_forward_hook(mk()))
    ntok = 0
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur_mask[0] = mask
            ntok += len(ri)
            m(input_ids=ids, use_cache=False)
    for h in handles:
        h.remove()
    means = {l: (sums[l] / ntok).float().cpu() for l in range(L_QWEN)}
    del m
    cleanup_gpu()
    return means, ntok


def cos_by_quartile(v1_dict, v2_dict):
    cs = []
    for l in range(L_QWEN):
        a = v1_dict[l].float().flatten()
        b = v2_dict[l].float().flatten()
        cs.append(float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)))
    qs = [round(statistics.mean(cs[i*9:(i+1)*9]), 4) for i in range(4)]
    return {
        "mean": round(statistics.mean(cs), 4),
        "median": round(statistics.median(cs), 4),
        "by_q": {"q0": qs[0], "q1": qs[1], "q2": qs[2], "q3": qs[3]},
        "per_layer": [round(x, 4) for x in cs],
    }


def run_ctrl2():
    out_path = os.path.join(OUT_DIR, "ctrl2_sft_vs_stock_diff.json")
    if os.path.exists(out_path):
        print("[ctrl2] Already exists, skipping.", flush=True)
        return
    print("\n================ CTRL 2: RL Static vs (Stock - SFT) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(SFT_BASE)

    # Load 24 leg_counting trajectories from s43_full_lora.json
    ds_l = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items_l = [ds_l[i] for i in range(200)]
    leg_rows = json.load(open(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_full_lora.json")))["samples"][:24]
    seqs_leg = []
    for i, r in enumerate(leg_rows):
        p = tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": items_l[i]["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs_leg.append((pi, ri))

    sft_means, ntok = extract_block_inc_means(SFT_BASE, seqs_leg)
    stock_means, _ = extract_block_inc_means(STOCK_QWEN, seqs_leg)
    inst_means, _ = extract_block_inc_means(STOCK_QWEN_INST, seqs_leg)

    diff_stock_sft = {l: stock_means[l] - sft_means[l] for l in range(L_QWEN)}
    diff_inst_sft = {l: inst_means[l] - sft_means[l] for l in range(L_QWEN)}

    # Compare against RL static vectors (leg s43, arith Full-FT, MATH s43)
    rl_leg = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_static_vectors.pt"), map_location="cpu", weights_only=False)["resid_mean"]
    rl_ar_t = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_fullft_arith/static_vectors.pt"), map_location="cpu", weights_only=False)["resid_mean"]
    rl_ar = {l: rl_ar_t[l] for l in range(L_QWEN)}
    rl_math = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/pilot_math500/static_vectors.pt"), map_location="cpu", weights_only=False)["resid_mean"]

    res = {
        "ntok": ntok,
        "norm_ratio_stock_minus_sft_vs_rl_leg": round(
            sum(diff_stock_sft[l].norm().item() for l in range(L_QWEN)) /
            max(sum(rl_leg[l].norm().item() for l in range(L_QWEN)), 1e-12), 3
        ),
        "cos_rl_leg_vs_stock_minus_sft": cos_by_quartile(rl_leg, diff_stock_sft),
        "cos_rl_arith_vs_stock_minus_sft": cos_by_quartile(rl_ar, diff_stock_sft),
        "cos_rl_math_vs_stock_minus_sft": cos_by_quartile(rl_math, diff_stock_sft),
        "cos_rl_leg_vs_inst_minus_sft": cos_by_quartile(rl_leg, diff_inst_sft),
        "cos_rl_arith_vs_inst_minus_sft": cos_by_quartile(rl_ar, diff_inst_sft),
        "cos_rl_math_vs_inst_minus_sft": cos_by_quartile(rl_math, diff_inst_sft),
    }

    # Causal steering test: inject (stock - SFT) and norm-matched (stock - SFT) into SFT_BASE on leg_counting (N=200)
    from vllm import LLM, SamplingParams
    prompts_l = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_l
    ]
    # Also test norm-matched direction of (stock - SFT) scaled to ||rl_leg|| per layer
    diff_stock_norm_matched = {
        l: diff_stock_sft[l] * (rl_leg[l].norm() / (diff_stock_sft[l].norm() + 1e-12))
        for l in range(L_QWEN)
    }
    diff_inst_norm_matched = {
        l: diff_inst_sft[l] * (rl_leg[l].norm() / (diff_inst_sft[l].norm() + 1e-12))
        for l in range(L_QWEN)
    }

    llm = LLM(
        model=SFT_BASE, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False,
        disable_log_stats=True, seed=9999,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999)
    causal = {}
    for tag, vecs in [
        ("sft_plus_stock_minus_sft_raw", diff_stock_sft),
        ("sft_plus_stock_minus_sft_normmatched", diff_stock_norm_matched),
        ("sft_plus_inst_minus_sft_normmatched", diff_inst_norm_matched),
    ]:
        install_vllm_resid_hooks(llm, vecs, sign=1.0, scale=1.0)
        outs = llm.generate(prompts_l, sp, use_tqdm=False)
        m, _ = score_rg_outputs("leg_counting", ds_l, items_l, outs)
        causal[tag] = m
        print(f"  [ctrl2 causal leg] {tag}: acc={m['acc']:.3f} fmt={m['format_rate']:.3f}", flush=True)
    res["causal_leg_counting"] = causal
    del llm
    cleanup_gpu()

    print(f"  [ctrl2 cos] leg vs (stock-SFT): mean={res['cos_rl_leg_vs_stock_minus_sft']['mean']:+.3f} q={res['cos_rl_leg_vs_stock_minus_sft']['by_q']}", flush=True)
    print(f"  [ctrl2 cos] arith vs (stock-SFT): mean={res['cos_rl_arith_vs_stock_minus_sft']['mean']:+.3f} q={res['cos_rl_arith_vs_stock_minus_sft']['by_q']}", flush=True)
    print(f"  [ctrl2 cos] math vs (stock-SFT): mean={res['cos_rl_math_vs_stock_minus_sft']['mean']:+.3f} q={res['cos_rl_math_vs_stock_minus_sft']['by_q']}", flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[ctrl2] Saved {out_path}", flush=True)


# =====================================================================
# CONTROL 3: Double-counting check (Base+resid_steer vs Base+ModBias vs Full RL)
# =====================================================================
def load_lora_factors(adapter_dir, dev):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    out = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
        for l in range(L_QWEN):
            for m in MODS:
                p = f"base_model.model.model.layers.{l}.{m}"
                A = sf.get_tensor(f"{p}.lora_A.weight").float().to(dev)
                B = sf.get_tensor(f"{p}.lora_B.weight").float().to(dev) * scale
                out[(l, m)] = (A, B)
    return out


def measure_layer_output_means(model, lin, seqs, mode="base", lora=None, resid_vecs=None, mod_vecs=None):
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    cur_mask = [None]
    out_sums = [None] * L_QWEN
    handles = []

    if mode == "lora":
        for (l, m), sub in lin.items():
            A, B = lora[(l, m)]
            def mk(A=A, B=B):
                def h(mod, inp, out):
                    return out + ((inp[0].float() @ A.T) @ B.T).to(out.dtype)
                return h
            handles.append(sub.register_forward_hook(mk()))
    elif mode == "mod_bias":
        for (l, m), sub in lin.items():
            v = mod_vecs[(l, m)].to(dev, dtype=dtype)
            def mk(v=v):
                def h(mod, inp, out):
                    return out + v
                return h
            handles.append(sub.register_forward_hook(mk()))

    for l, layer in enumerate(model.model.layers):
        v_res = resid_vecs[l].to(dev, dtype=dtype) if mode == "resid" else None
        def mk_l(l=l, v_res=v_res):
            def h(mod, inp, out):
                h_out = out[0] if isinstance(out, tuple) else out
                if v_res is not None:
                    h_out = h_out + v_res
                s = h_out[0][cur_mask[0]].double().sum(0)
                out_sums[l] = s if out_sums[l] is None else out_sums[l] + s
                if v_res is not None:
                    return (h_out,) + out[1:] if isinstance(out, tuple) else h_out
                return out
            return h
        handles.append(layer.register_forward_hook(mk_l()))

    ntok = 0
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur_mask[0] = mask
            ntok += len(ri)
            model(input_ids=ids, use_cache=False)

    for h in handles:
        h.remove()
    return {l: (out_sums[l] / ntok).float().cpu() for l in range(L_QWEN)}, ntok


def summarize_shift_match(base_m, rl_m, steered_m):
    norm_ratios, rel_errs, coss = [], [], []
    for l in range(L_QWEN):
        target = (rl_m[l] - base_m[l]).float()
        actual = (steered_m[l] - base_m[l]).float()
        tn = target.norm().item()
        an = actual.norm().item()
        norm_ratios.append(an / (tn + 1e-12))
        rel_errs.append((actual - target).norm().item() / (tn + 1e-12))
        coss.append(float(torch.dot(actual, target) / (an * tn + 1e-12)))
    return {
        "mean_norm_ratio": round(statistics.mean(norm_ratios), 3),
        "median_norm_ratio": round(statistics.median(norm_ratios), 3),
        "max_norm_ratio": round(max(norm_ratios), 3),
        "by_q_norm_ratio": [round(statistics.mean(norm_ratios[i*9:(i+1)*9]), 3) for i in range(4)],
        "mean_rel_l2_err": round(statistics.mean(rel_errs), 3),
        "by_q_rel_l2_err": [round(statistics.mean(rel_errs[i*9:(i+1)*9]), 3) for i in range(4)],
        "mean_cos": round(statistics.mean(coss), 3),
        "by_q_cos": [round(statistics.mean(coss[i*9:(i+1)*9]), 3) for i in range(4)],
    }


def run_ctrl3():
    out_path = os.path.join(OUT_DIR, "ctrl3_double_counting_check.json")
    if os.path.exists(out_path):
        print("[ctrl3] Already exists, skipping.", flush=True)
        return
    print("\n================ CTRL 3: Double-Counting Check ================", flush=True)
    tok = AutoTokenizer.from_pretrained(SFT_BASE)
    model = AutoModelForCausalLM.from_pretrained(SFT_BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    lin = {}
    for l in range(L_QWEN):
        for m in MODS:
            sub = model.model.layers[l]
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub

    out = {}
    # Task 1: leg_counting s43
    ds_l = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    leg_rows = json.load(open(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_full_lora.json")))["samples"][:24]
    seqs_l = []
    for i, r in enumerate(leg_rows):
        p = tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": ds_l[i]["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs_l.append((pi, ri))
    sv_l = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_static_vectors.pt"), map_location="cpu", weights_only=False)
    lora_l = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/leg_counting_clean/r8"), dev)
    bm, ntok = measure_layer_output_means(model, lin, seqs_l, mode="base")
    rm, _ = measure_layer_output_means(model, lin, seqs_l, mode="lora", lora=lora_l)
    resm, _ = measure_layer_output_means(model, lin, seqs_l, mode="resid", resid_vecs=sv_l["resid_mean"])
    modm, _ = measure_layer_output_means(model, lin, seqs_l, mode="mod_bias", mod_vecs=sv_l["mod_mean"])
    out["leg_counting_s43"] = {
        "ntok": ntok,
        "base_plus_resid_steer": summarize_shift_match(bm, rm, resm),
        "base_plus_mod_bias": summarize_shift_match(bm, rm, modm),
    }
    print("  [ctrl3 leg] resid_steer:", out["leg_counting_s43"]["base_plus_resid_steer"]["by_q_norm_ratio"], "cos=", out["leg_counting_s43"]["base_plus_resid_steer"]["mean_cos"], flush=True)
    print("  [ctrl3 leg] mod_bias   :", out["leg_counting_s43"]["base_plus_mod_bias"]["by_q_norm_ratio"], "cos=", out["leg_counting_s43"]["base_plus_mod_bias"]["mean_cos"], flush=True)

    # Task 2: MATH-500 s43
    items_m, prompts_m = pm.load_math500(tok, n=500)
    math_rows = json.load(open(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math500_full/full_lora_step150.json")))["rows"][:24]
    seqs_m = []
    for p, r in zip(prompts_m[:24], math_rows):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs_m.append((pi, ri))
    sv_m = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/pilot_math500/static_vectors.pt"), map_location="cpu", weights_only=False)
    lora_m = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math_r8/checkpoint-150"), dev)
    bm, ntok = measure_layer_output_means(model, lin, seqs_m, mode="base")
    rm, _ = measure_layer_output_means(model, lin, seqs_m, mode="lora", lora=lora_m)
    resm, _ = measure_layer_output_means(model, lin, seqs_m, mode="resid", resid_vecs=sv_m["resid_mean"])
    modm, _ = measure_layer_output_means(model, lin, seqs_m, mode="mod_bias", mod_vecs=sv_m["mod_mean"])
    out["math500_s43"] = {
        "ntok": ntok,
        "base_plus_resid_steer": summarize_shift_match(bm, rm, resm),
        "base_plus_mod_bias": summarize_shift_match(bm, rm, modm),
    }
    print("  [ctrl3 math] resid_steer:", out["math500_s43"]["base_plus_resid_steer"]["by_q_norm_ratio"], "cos=", out["math500_s43"]["base_plus_resid_steer"]["mean_cos"], flush=True)
    print("  [ctrl3 math] mod_bias   :", out["math500_s43"]["base_plus_mod_bias"]["by_q_norm_ratio"], "cos=", out["math500_s43"]["base_plus_mod_bias"]["mean_cos"], flush=True)

    del model
    cleanup_gpu()
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[ctrl3] Saved {out_path}", flush=True)


# =====================================================================
# CONTROL 4: SmolLM3-3B prompting control (running-sum instruction & 2-shot)
# =====================================================================
def run_ctrl4():
    out_path = os.path.join(OUT_DIR, "ctrl4_smollm3_prompt_control.json")
    if os.path.exists(out_path):
        print("[ctrl4] Already exists, skipping.", flush=True)
        return
    print("\n================ CTRL 4: SmolLM3-3B Prompting Control ================", flush=True)
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(SMOLLM3)
    ds = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items = [ds[i] for i in range(200)]

    sys_base = "/no_think\nYou are a helpful assistant. Think step-by-step concisely, then put your final answer inside <answer> and </answer> tags."
    sys_inst = (
        "/no_think\nYou are a helpful assistant. For every animal mentioned, write one line showing: "
        "count x legs_per_animal = subtotal, and maintain an explicit running sum after every single line "
        "(e.g., Running total: 0 + 8 = 8, then 8 + 6 = 14). Put the final total integer inside <answer> and </answer> tags."
    )
    fewshot_msgs = [
        {"role": "system", "content": sys_inst},
        {"role": "user", "content": "How many legs are there in total if you have 3 ducks, 2 cats, and 1 spider?"},
        {"role": "assistant", "content": (
            "1. Ducks: 3 x 2 = 6 legs. Running total: 0 + 6 = 6.\n"
            "2. Cats: 2 x 4 = 8 legs. Running total: 6 + 8 = 14.\n"
            "3. Spider: 1 x 8 = 8 legs. Running total: 14 + 8 = 22.\n"
            "<answer>22</answer>"
        )},
        {"role": "user", "content": "How many legs are there in total if you have 4 ants, 2 snakes, and 5 chickens?"},
        {"role": "assistant", "content": (
            "1. Ants: 4 x 6 = 24 legs. Running total: 0 + 24 = 24.\n"
            "2. Snakes: 2 x 0 = 0 legs. Running total: 24 + 0 = 24.\n"
            "3. Chickens: 5 x 2 = 10 legs. Running total: 24 + 10 = 34.\n"
            "<answer>34</answer>"
        )},
    ]

    llm = LLM(
        model=SMOLLM3, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False,
        disable_log_stats=True, seed=9999,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999)

    results = {}
    for tag, builder in [
        ("baseline_prompt", lambda q: [{"role": "system", "content": sys_base}, {"role": "user", "content": q}]),
        ("explicit_running_sum_prompt", lambda q: [{"role": "system", "content": sys_inst}, {"role": "user", "content": q}]),
        ("twoshot_running_sum_prompt", lambda q: fewshot_msgs + [{"role": "user", "content": q}]),
    ]:
        prompts = [tok.apply_chat_template(builder(it["question"]), tokenize=False, add_generation_prompt=True) for it in items]
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        m, _ = score_rg_outputs("leg_counting", ds, items, outs)
        m["elapsed_s"] = round(time.time() - t0, 1)
        results[tag] = m
        print(f"  [ctrl4 SmolLM3] {tag}: acc={m['acc']:.3f} fmt={m['format_rate']:.3f} chars={m['mean_chars']:.0f}", flush=True)

    del llm
    cleanup_gpu()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[ctrl4] Saved {out_path}", flush=True)


# =====================================================================
# CONTROL 5: Trained-update null (100-step SFT LoRA r=8 on leg_counting)
# =====================================================================
def run_ctrl5():
    out_path = os.path.join(OUT_DIR, "ctrl5_sft_trained_null.json")
    sft_adapter_dir = os.path.join(OUT_DIR, "sft_null_leg_r8")
    if os.path.exists(out_path):
        print("[ctrl5] Already exists, skipping.", flush=True)
        return
    print("\n================ CTRL 5: Trained SFT LoRA Null (leg_counting) ================", flush=True)
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(SFT_BASE)
    # Step 5A: Generate 160 training-split (seed=42, disjoint from eval seed=9999) correct trajectories
    # from leg_counting LoRA r8 to serve as SFT targets.
    sft_data_path = os.path.join(OUT_DIR, "ctrl5_sft_train_data.json")
    if not os.path.exists(sft_data_path):
        ds_tr = reasoning_gym.create_dataset("leg_counting", size=220, seed=42)
        items_tr = [ds_tr[i] for i in range(220)]
        prompts_tr = [
            tok.apply_chat_template(
                [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
                tokenize=False, add_generation_prompt=True,
            ) for it in items_tr
        ]
        llm = LLM(
            model=SFT_BASE, dtype="bfloat16", max_model_len=1536,
            gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False,
            enable_lora=True, max_lora_rank=16, disable_log_stats=True, seed=42,
        )
        lora_l = LoRARequest("leg_teacher", 1, os.path.join(ROOT, "experiments/constant_nudge/results/leg_counting_clean/r8"))
        sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=42)
        outs = llm.generate(prompts_tr, sp, lora_request=lora_l, use_tqdm=False)
        pairs = []
        for it, p, o in zip(items_tr, prompts_tr, outs):
            txt = o.outputs[0].text
            ans = elv.extract_answer(txt)
            if ans is not None and float(ds_tr.score_answer(ans, it)) >= 0.5:
                pairs.append({"prompt": p, "response": txt})
        del llm
        cleanup_gpu()
        with open(sft_data_path, "w") as f:
            json.dump(pairs, f)
        print(f"  [ctrl5] Collected {len(pairs)} correct train-seed SFT pairs", flush=True)
    else:
        pairs = json.load(open(sft_data_path))

    # Step 5B: Train 100-step SFT LoRA r=8 (same 7 modules, lr=5e-5, AdamW)
    if not os.path.exists(os.path.join(sft_adapter_dir, "adapter_model.safetensors")):
        base_m = AutoModelForCausalLM.from_pretrained(SFT_BASE, torch_dtype=torch.bfloat16, device_map="cuda")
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
            step_loss = 0.0
            for ga in range(grad_accum):
                ex = pairs[(step * grad_accum + ga) % len(pairs)]
                pi = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
                ri = tok(ex["response"] + tok.eos_token, add_special_tokens=False)["input_ids"][:640]
                ids = torch.tensor([pi + ri], device=dev)
                labels = torch.tensor([[-100] * len(pi) + ri], device=dev)
                loss = peft_m(input_ids=ids, labels=labels).loss / grad_accum
                loss.backward()
                step_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(peft_m.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            losses.append(step_loss)
            if (step + 1) % 25 == 0:
                print(f"  [ctrl5 SFT] step {step+1}/100 loss={sum(losses[-25:])/25:.4f} ({time.time()-t0:.1f}s)", flush=True)
        os.makedirs(sft_adapter_dir, exist_ok=True)
        peft_m.save_pretrained(sft_adapter_dir)
        del peft_m, base_m, opt
        cleanup_gpu()

    # Step 5C: Extract mod_R2, resid_R2 (overall, by quartile, and RMS-normalized), and static vectors
    ds_eval = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items_eval = [ds_eval[i] for i in range(200)]
    prompts_eval = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_eval
    ]
    # Score full SFT LoRA first to get trajectories
    llm = LLM(
        model=SFT_BASE, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False,
        enable_lora=True, max_lora_rank=16, disable_log_stats=True, seed=9999,
    )
    lora_sft = LoRARequest("sft_null", 1, sft_adapter_dir)
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999)
    outs_full = llm.generate(prompts_eval, sp, lora_request=lora_sft, use_tqdm=False)
    m_full, rows_full = score_rg_outputs("leg_counting", ds_eval, items_eval, outs_full)
    del llm
    cleanup_gpu()

    # Extract on 24 trajectories (disjoint train pairs[:24] OR eval[:24] — use eval[:24] for apples-to-apples + report heldout[24:])
    seqs = []
    for p, r in zip(prompts_eval[:24], rows_full[:24]):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs.append((pi, ri))

    model = AutoModelForCausalLM.from_pretrained(SFT_BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    ad = load_lora_factors(sft_adapter_dir, dev)
    lin = {}
    for l in range(L_QWEN):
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

    # Residual-stream block-inc R2 (overall + per-layer + RMS-normalized)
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
    cur_inc = [None] * L_QWEN
    blk_h = []
    for l, layer in enumerate(model.model.layers):
        def mk_b(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                cur_inc[l] = (h_out - h_in)[cur_mask[0]].float().clone()
            return h
        blk_h.append(layer.register_forward_hook(mk_b()))
    d_sum = [None] * L_QWEN
    d_sq = [0.0] * L_QWEN
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur_mask[0] = mask
            active[0] = False
            model(input_ids=ids, use_cache=False)
            base_inc = [cur_inc[l] for l in range(L_QWEN)]
            active[0] = True
            model(input_ids=ids, use_cache=False)
            for l in range(L_QWEN):
                d = (cur_inc[l] - base_inc[l]).double()
                d_sum[l] = d.sum(0) if d_sum[l] is None else d_sum[l] + d.sum(0)
                d_sq[l] += float((d ** 2).sum().item())
    for h in ad_h + blk_h:
        h.remove()
    resid_mean = {l: (d_sum[l] / ntok).float().cpu() for l in range(L_QWEN)}
    per_layer_r2 = [
        round(float((d_sum[l] ** 2).sum().item()) / ntok / max(d_sq[l], 1e-12), 4)
        for l in range(L_QWEN)
    ]
    resid_r2_pooled = round(sum(float((d_sum[l] ** 2).sum().item()) / ntok for l in range(L_QWEN)) / max(sum(d_sq), 1e-12), 4)
    resid_r2_unweighted = round(statistics.mean(per_layer_r2), 4)
    by_q = {f"q{i}": round(statistics.mean(per_layer_r2[i*9:(i+1)*9]), 4) for i in range(4)}

    # Also compute weight Frobenius norm of SFT LoRA vs GRPO LoRA s43
    def lora_fro(ad_dict):
        return math.sqrt(sum(float(((B @ A) ** 2).sum().item()) for A, B in ad_dict.values()))
    sft_fro = round(lora_fro(ad), 3)
    grpo_ad = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/leg_counting_clean/r8"), dev)
    grpo_fro = round(lora_fro(grpo_ad), 3)

    # Cosine between SFT static mean and GRPO s43 static mean
    grpo_sv = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_static_vectors.pt"), map_location="cpu", weights_only=False)["resid_mean"]
    cos_sft_vs_grpo = cos_by_quartile(resid_mean, grpo_sv)

    del model
    cleanup_gpu()

    # Step 5D: Causal eval of SFT LoRA's static shift (Base + resid_steer, Base + ModBias)
    llm = LLM(
        model=SFT_BASE, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.55, enforce_eager=True, enable_prefix_caching=False,
        disable_log_stats=True, seed=9999,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999)
    install_vllm_resid_hooks(llm, resid_mean, sign=1.0, scale=1.0)
    m_res, _ = score_rg_outputs("leg_counting", ds_eval, items_eval, llm.generate(prompts_eval, sp, use_tqdm=False))

    # Install mod_bias hooks
    def _setup_mb(model):
        if hasattr(model, "_w2_handles"):
            for h in model._w2_handles:
                h.remove()
        model._w2_handles = []
        dev_m = next(model.parameters()).device
        dtype_m = next(model.parameters()).dtype
        for l in range(L_QWEN):
            layer = model.model.layers[l]
            qkv = torch.cat([mod_mean[(l, f"self_attn.{k}_proj")] for k in ("q", "k", "v")]).to(dev_m, dtype=dtype_m)
            gu = torch.cat([mod_mean[(l, f"mlp.{k}_proj")] for k in ("gate", "up")]).to(dev_m, dtype=dtype_m)
            o = mod_mean[(l, "self_attn.o_proj")].to(dev_m, dtype=dtype_m)
            dn = mod_mean[(l, "mlp.down_proj")].to(dev_m, dtype=dtype_m)
            for sub, vec in [(layer.self_attn.qkv_proj, qkv), (layer.self_attn.o_proj, o), (layer.mlp.gate_up_proj, gu), (layer.mlp.down_proj, dn)]:
                def mk(vec=vec):
                    def h(mod, inp, out):
                        return (out[0] + vec,) + out[1:] if isinstance(out, tuple) else out + vec
                    return h
                model._w2_handles.append(sub.register_forward_hook(mk()))
    llm.apply_model(_setup_mb)
    m_mb, _ = score_rg_outputs("leg_counting", ds_eval, items_eval, llm.generate(prompts_eval, sp, use_tqdm=False))
    del llm
    cleanup_gpu()

    res = {
        "ntok": ntok,
        "sft_lora_fro_norm": sft_fro,
        "grpo_s43_lora_fro_norm": grpo_fro,
        "mod_r2": mod_r2,
        "resid_r2_pooled": resid_r2_pooled,
        "resid_r2_unweighted_mean": resid_r2_unweighted,
        "resid_r2_by_q": by_q,
        "per_layer_r2": per_layer_r2,
        "cos_sft_vs_grpo_s43": cos_sft_vs_grpo,
        "causal": {
            "full_sft_lora": m_full,
            "sft_resid_steer_all": m_res,
            "sft_static_mod_bias": m_mb,
        },
    }
    print(f"  [ctrl5 SFT null] full={m_full['acc']:.3f} | ModBias={m_mb['acc']:.3f} | Resid={m_res['acc']:.3f} | mod_R2={mod_r2:.4f} | resid_R2={resid_r2_pooled:.4f} (unw={resid_r2_unweighted:.4f}) | cos_vs_GRPO={cos_sft_vs_grpo['mean']:+.3f}", flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[ctrl5] Saved {out_path}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="ctrl1,ctrl2,ctrl3,ctrl4,ctrl5")
    args = ap.parse_args()
    selected = [x.strip() for x in args.only.split(",") if x.strip()]
    dispatch = {
        "ctrl1": run_ctrl1,
        "ctrl2": run_ctrl2,
        "ctrl3": run_ctrl3,
        "ctrl4": run_ctrl4,
        "ctrl5": run_ctrl5,
    }
    for k in selected:
        dispatch[k]()


if __name__ == "__main__":
    main()
