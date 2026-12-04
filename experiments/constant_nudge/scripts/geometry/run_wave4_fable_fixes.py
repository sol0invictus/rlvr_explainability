"""Wave 4 Verification Suite addressing Fable's v4 review concerns (crash-safe, separate-process stages).

Stages (invoke via --stage <name>; run HF and vLLM stages in separate processes):
  s1a_cond_only_qwen4b : Concern C (does cond_only regenerate the static residual shift?),
                         Concern E (double-counting overshoot on countdown & Full-FT arithmetic),
                         exact all-layer unweighted R^2_resid for Qwen3-4B runs,
                         and Concern C/E sequential layer-wise extraction (seq_resid) for Qwen3-4B.
  s1b_cond_only_7b     : Same Concern C & sequential extraction for Stock Qwen2.5-7B & Stock OLMo-3-7B,
                         plus exact all-layer unweighted R^2_resid for SmolLM3-3B & Stock Qwen3-Inst.
  s2a_vllm_qwen4b      : vLLM eval of Base+seq_resid (leg_counting s43, MATH-500 s43),
                         Full-rand on leg_counting seeds 42 & 44 (completing all 3 seeds),
                         and 2-shot prompt baselines (Concern H) on Qwen3-4B dense tasks.
  s2b_vllm_qwen25_7b   : vLLM eval on Stock Qwen2.5-7B MATH-500 (N=500): Base+seq_resid & 2-shot baseline.
  s2c_vllm_olmo3_7b    : vLLM eval on Stock OLMo-3-7B MATH-500 (N=500): Base+seq_resid & 2-shot baseline.
  s3_unrelated_sft     : Concern F unrelated-text SFT LoRA r=8 null (100 steps on WikiText-2 prose,
                         both raw and Frobenius-norm-matched to GRPO), extracting R^2_mod, R^2_resid,
                         all-layer unweighted R^2_resid, and cosine vs GRPO on leg_counting & MATH-500.
  s4_unrelated_sft_eval: vLLM eval of unrelated-text SFT LoRA (full, ModBias, Base+36v) on leg_counting & MATH-500.
"""

import argparse
import gc
import importlib.util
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
import reasoning_gym
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "constant_nudge", "scripts", "real_math"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "constant_nudge", "scripts", "qwen25_7b"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "constant_nudge", "scripts", "olmo3_7b"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "constant_nudge", "scripts", "geometry"))

_spec = importlib.util.spec_from_file_location(
    "elv", os.path.join(ROOT, "experiments", "countdown_lora", "rank_sweep", "eval_lora_vllm.py")
)
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)

import pilot_math as pm
import pilot_qwen25_7b_math as p7
import pilot_olmo3_7b_math as po3

OUT_DIR = os.path.join(ROOT, "experiments", "constant_nudge", "results", "geometry", "wave4_fable_fixes")
os.makedirs(OUT_DIR, exist_ok=True)

SFT_BASE = os.path.join(ROOT, "outputs", "sft_qwen3_4b")
FULLFT_ARITH = os.path.join(ROOT, "outputs", "fullft_arith_nolp")
Q7_MODEL = "Qwen/Qwen2.5-7B"
OLMO3_MODEL = "allenai/Olmo-3-1025-7B"
SMOLLM3_MODEL = "HuggingFaceTB/SmolLM3-3B"
STOCK_QWEN_INST = "Qwen/Qwen3-4B-Instruct-2507"

MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def mcnemar_exact(corr_a, corr_b):
    n10 = sum(1 for a, b in zip(corr_a, corr_b) if (not a) and b)
    n01 = sum(1 for a, b in zip(corr_a, corr_b) if a and (not b))
    n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "p_exact": 1.0}
    k = min(n10, n01)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"n10": n10, "n01": n01, "p_exact": min(1.0, p)}


def load_rows_any(path):
    d = json.load(open(path))
    if isinstance(d, list):
        return d
    for k in ("samples", "rows", "items", "records"):
        if k in d and isinstance(d[k], list):
            return d[k]
    raise KeyError(f"Unknown row key in {path}: {list(d.keys())}")


def get_linear_map(model, num_layers):
    lin = {}
    for l in range(num_layers):
        for m in MODS:
            sub = model.model.layers[l]
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub
    return lin


def load_lora_factors(adapter_dir, num_layers, dev):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    out = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
        for l in range(num_layers):
            for m in MODS:
                p = f"base_model.model.model.layers.{l}.{m}"
                A = sf.get_tensor(f"{p}.lora_A.weight").float().to(dev)
                B = sf.get_tensor(f"{p}.lora_B.weight").float().to(dev) * scale
                out[(l, m)] = (A, B)
    return out


def to_resid_dict(vecs, num_layers):
    if isinstance(vecs, torch.Tensor):
        return {l: vecs[l].float().cpu() for l in range(num_layers)}
    return {int(l): v.float().cpu() for l, v in vecs.items()}


def measure_condition_residuals(model, lin, num_layers, seqs, mode="base", lora=None, resid_vecs=None, mod_vecs=None, base_per_seq=None):
    """Run HF forward pass and collect per-layer mean residual vectors AND (if base_per_seq is given)
    exact pooled & per-layer R^2_resid = ||mean(h - h_base)||^2 / E[||h - h_base||^2].
    """
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    cur_mask = [None]
    cur_idx = [0]
    out_sums = [None] * num_layers
    diff_sums = [None] * num_layers
    diff_sq = [0.0] * num_layers
    saved_per_seq = [[] for _ in range(num_layers)] if base_per_seq is None else None
    handles = []

    if mode in ("lora", "cond_only", "full_minus_resid"):
        for (l, m), sub in lin.items():
            A, B = lora[(l, m)]
            mv = mod_vecs[(l, m)].to(dev, dtype=dtype) if (mode == "cond_only" and mod_vecs is not None) else None
            def mk(A=A, B=B, mv=mv):
                def h(mod, inp, out):
                    delta = ((inp[0].float() @ A.T) @ B.T).to(out.dtype)
                    if mv is not None:
                        return out + delta - mv
                    return out + delta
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
        v_res = None
        if mode == "resid" and resid_vecs is not None:
            v_res = resid_vecs[l].to(dev, dtype=dtype)
        elif mode == "full_minus_resid" and resid_vecs is not None:
            v_res = (-resid_vecs[l]).to(dev, dtype=dtype)

        def mk_l(l=l, v_res=v_res):
            def h(mod, inp, out):
                h_out = out[0] if isinstance(out, tuple) else out
                if v_res is not None:
                    h_out = h_out + v_res
                t = h_out[0][cur_mask[0]].float()  # [T_resp, d]
                s = t.double().sum(0)
                out_sums[l] = s if out_sums[l] is None else out_sums[l] + s
                if base_per_seq is None:
                    saved_per_seq[l].append(t.cpu())
                else:
                    diff = t - base_per_seq[l][cur_idx[0]].to(dev)
                    ds = diff.double().sum(0)
                    diff_sums[l] = ds if diff_sums[l] is None else diff_sums[l] + ds
                    diff_sq[l] += diff.double().pow(2).sum().item()
                if v_res is not None:
                    return (h_out,) + out[1:] if isinstance(out, tuple) else h_out
                return out
            return h
        handles.append(layer.register_forward_hook(mk_l()))

    ntok = 0
    with torch.no_grad():
        for i, (pi, ri) in enumerate(seqs):
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur_mask[0] = mask
            cur_idx[0] = i
            ntok += len(ri)
            model(input_ids=ids, use_cache=False)

    for h in handles:
        h.remove()

    means = {l: (out_sums[l] / ntok).float().cpu() for l in range(num_layers)}
    r2_info = None
    if base_per_seq is not None:
        per_layer_r2 = []
        tot_mean_sq = 0.0
        tot_diff_sq = 0.0
        for l in range(num_layers):
            mu = diff_sums[l] / ntok
            msq = mu.pow(2).sum().item()
            dsq_mean = diff_sq[l] / ntok
            r2_l = msq / (dsq_mean + 1e-12)
            per_layer_r2.append(round(r2_l, 4))
            tot_mean_sq += msq
            tot_diff_sq += dsq_mean
        qsz = num_layers // 4
        r2_info = {
            "pooled_r2": round(tot_mean_sq / (tot_diff_sq + 1e-12), 4),
            "unweighted_r2": round(statistics.mean(per_layer_r2), 4),
            "by_q_unw_r2": [round(statistics.mean(per_layer_r2[q*qsz:(q+1)*qsz]), 4) for q in range(4)],
            "per_layer_r2": per_layer_r2,
        }
    return means, ntok, saved_per_seq, r2_info


def summarize_shift_vs_full(base_m, full_m, test_m, num_layers, r2_info=None):
    norm_ratios, rel_errs, coss = [], [], []
    for l in range(num_layers):
        target = (full_m[l] - base_m[l]).float()
        actual = (test_m[l] - base_m[l]).float()
        tn = target.norm().item()
        an = actual.norm().item()
        norm_ratios.append(an / (tn + 1e-12))
        rel_errs.append((actual - target).norm().item() / (tn + 1e-12))
        coss.append(float(torch.dot(actual, target) / (an * tn + 1e-12)))
    qsz = num_layers // 4
    res = {
        "mean_norm_ratio": round(statistics.mean(norm_ratios), 3),
        "median_norm_ratio": round(statistics.median(norm_ratios), 3),
        "max_norm_ratio": round(max(norm_ratios), 3),
        "by_q_norm_ratio": [round(statistics.mean(norm_ratios[i*qsz:(i+1)*qsz]), 3) for i in range(4)],
        "mean_rel_l2_err": round(statistics.mean(rel_errs), 3),
        "by_q_rel_l2_err": [round(statistics.mean(rel_errs[i*qsz:(i+1)*qsz]), 3) for i in range(4)],
        "mean_cos": round(statistics.mean(coss), 3),
        "by_q_cos": [round(statistics.mean(coss[i*qsz:(i+1)*qsz]), 3) for i in range(4)],
    }
    if r2_info is not None:
        res["resid_r2"] = r2_info
    return res


class _StopAfterLayer(Exception):
    pass


def sequential_extract_resid(model, num_layers, seqs, full_means):
    """Fit sequential layer-wise static steering vectors mu_0^seq .. mu_{L-1}^seq so that
    Base + seq_resid reproduces Full RL's exact per-layer mean residual shift (1.000x, zero overshoot, zero undershoot).
    Uses early-exit exception after layer l so total compute is ~L/2 forward passes (~30-45s).
    """
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    seq_vecs = {}
    cur_mask = [None]

    for l in range(num_layers):
        handles = []
        # Install already-fitted vectors for 0 .. l-1
        for prev in range(l):
            vp = seq_vecs[prev].to(dev, dtype=dtype)
            def mk_prev(vp=vp):
                def h(mod, inp, out):
                    if isinstance(out, tuple):
                        return (out[0] + vp,) + out[1:]
                    return out + vp
                return h
            handles.append(model.model.layers[prev].register_forward_hook(mk_prev()))

        # Record layer l output and stop immediately
        acc_sum = [None]
        def mk_cur():
            def h(mod, inp, out):
                h_out = out[0] if isinstance(out, tuple) else out
                s = h_out[0][cur_mask[0]].double().sum(0)
                acc_sum[0] = s if acc_sum[0] is None else acc_sum[0] + s
                raise _StopAfterLayer()
            return h
        handles.append(model.model.layers[l].register_forward_hook(mk_cur()))

        ntok = 0
        with torch.no_grad():
            for pi, ri in seqs:
                ids = torch.tensor([pi + ri], device=dev)
                mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
                mask[len(pi):] = True
                cur_mask[0] = mask
                ntok += len(ri)
                try:
                    model(input_ids=ids, use_cache=False)
                except _StopAfterLayer:
                    pass

        for h in handles:
            h.remove()

        cur_mean = (acc_sum[0] / ntok).float().cpu()
        seq_vecs[l] = (full_means[l] - cur_mean).float().cpu()

    return seq_vecs


def build_rg_seqs(tok, task_name, rows_path, n_extract=24, max_resp=512):
    ds = reasoning_gym.create_dataset(task_name, size=200, seed=9999)
    rows = load_rows_any(rows_path)[:n_extract]
    seqs = []
    for i, r in enumerate(rows):
        p = tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": ds[i]["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        pi = tok(p, add_special_tokens=False)["input_ids"]
        resp = r.get("response", r.get("output", r.get("generated", "")))
        ri = tok(resp, add_special_tokens=False)["input_ids"][:max_resp]
        if ri:
            seqs.append((pi, ri))
    return seqs


def build_math_seqs_qwen4b(tok, rows_path, n_extract=24, max_resp=512):
    items, prompts = pm.load_math500(tok, n=500)
    rows = load_rows_any(rows_path)[:n_extract]
    seqs = []
    for p, r in zip(prompts[:n_extract], rows):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        resp = r.get("response", r.get("output", ""))
        ri = tok(resp, add_special_tokens=False)["input_ids"][:max_resp]
        if ri:
            seqs.append((pi, ri))
    return seqs


def build_math_seqs_qwen25(tok, rows_path, n_extract=24, max_resp=512):
    items, prompts = p7.load_math500(tok, n=500)
    rows = load_rows_any(rows_path)[:n_extract]
    seqs = []
    for p, r in zip(prompts[:n_extract], rows):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        resp = r.get("response", r.get("output", ""))
        ri = tok(resp, add_special_tokens=False)["input_ids"][:max_resp]
        if ri:
            seqs.append((pi, ri))
    return seqs


def build_math_seqs_olmo3(tok, rows_path, n_extract=24, max_resp=512):
    items, prompts = po3.load_math500(tok, n=500)
    rows = load_rows_any(rows_path)[:n_extract]
    seqs = []
    for p, r in zip(prompts[:n_extract], rows):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        resp = r.get("response", r.get("output", ""))
        ri = tok(resp, add_special_tokens=False)["input_ids"][:max_resp]
        if ri:
            seqs.append((pi, ri))
    return seqs


# =====================================================================
# STAGE 1A: Qwen3-4B cond_only shift + overshoot (countdown, arith) + seq_resid
# =====================================================================
def run_s1a(force=False):
    out_path = os.path.join(OUT_DIR, "s1a_cond_only_and_overshoot_qwen4b.json")
    seq_path = os.path.join(OUT_DIR, "s1a_seq_resid_qwen4b.pt")
    if os.path.exists(out_path) and os.path.exists(seq_path) and not force:
        print("[s1a] Already exists, skipping.", flush=True)
        return
    t0 = time.time()
    print("\n================ STAGE 1A: Qwen3-4B cond_only + overshoot + seq_resid ================", flush=True)
    tok = AutoTokenizer.from_pretrained(SFT_BASE)
    model = AutoModelForCausalLM.from_pretrained(SFT_BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    L = 36
    lin = get_linear_map(model, L)

    out = {}
    seq_save = {}

    # --- Task 1: leg_counting s43 ---
    print("  [s1a] leg_counting s43...", flush=True)
    seqs_leg = build_rg_seqs(tok, "leg_counting", os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_full_lora.json"))
    sv_leg = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_static_vectors.pt"), map_location="cpu", weights_only=False)
    lora_leg = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/leg_counting_clean/r8"), L, dev)
    rvec_leg = to_resid_dict(sv_leg["resid_mean"], L)
    mvec_leg = sv_leg["mod_mean"]

    bm, ntok, b_seq, _ = measure_condition_residuals(model, lin, L, seqs_leg, mode="base")
    fm, _, _, f_r2 = measure_condition_residuals(model, lin, L, seqs_leg, mode="lora", lora=lora_leg, base_per_seq=b_seq)
    cm, _, _, c_r2 = measure_condition_residuals(model, lin, L, seqs_leg, mode="cond_only", lora=lora_leg, mod_vecs=mvec_leg, base_per_seq=b_seq)
    fmr, _, _, fmr_r2 = measure_condition_residuals(model, lin, L, seqs_leg, mode="full_minus_resid", lora=lora_leg, resid_vecs=rvec_leg, base_per_seq=b_seq)
    mbm, _, _, mb_r2 = measure_condition_residuals(model, lin, L, seqs_leg, mode="mod_bias", mod_vecs=mvec_leg, base_per_seq=b_seq)
    rsm, _, _, rs_r2 = measure_condition_residuals(model, lin, L, seqs_leg, mode="resid", resid_vecs=rvec_leg, base_per_seq=b_seq)

    seq_leg = sequential_extract_resid(model, L, seqs_leg, fm)
    sqm, _, _, sq_r2 = measure_condition_residuals(model, lin, L, seqs_leg, mode="resid", resid_vecs=seq_leg, base_per_seq=b_seq)
    seq_save["leg_counting_s43"] = seq_leg

    out["leg_counting_s43"] = {
        "ntok": ntok,
        "full_lora_r2": f_r2,
        "cond_only": summarize_shift_vs_full(bm, fm, cm, L, c_r2),
        "full_minus_resid": summarize_shift_vs_full(bm, fm, fmr, L, fmr_r2),
        "base_plus_mod_bias": summarize_shift_vs_full(bm, fm, mbm, L, mb_r2),
        "base_plus_resid_steer": summarize_shift_vs_full(bm, fm, rsm, L, rs_r2),
        "base_plus_seq_resid": summarize_shift_vs_full(bm, fm, sqm, L, sq_r2),
    }
    print(f"    leg full_r2={f_r2['pooled_r2']}/{f_r2['unweighted_r2']} | cond_only ratio={out['leg_counting_s43']['cond_only']['mean_norm_ratio']} cos={out['leg_counting_s43']['cond_only']['mean_cos']} r2={c_r2['pooled_r2']}/{c_r2['unweighted_r2']} | full-36v ratio={out['leg_counting_s43']['full_minus_resid']['mean_norm_ratio']} cos={out['leg_counting_s43']['full_minus_resid']['mean_cos']} | seq ratio={out['leg_counting_s43']['base_plus_seq_resid']['mean_norm_ratio']} cos={out['leg_counting_s43']['base_plus_seq_resid']['mean_cos']}", flush=True)

    # --- Task 2: MATH-500 s43 ---
    print("  [s1a] MATH-500 s43...", flush=True)
    seqs_m = build_math_seqs_qwen4b(tok, os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math500_full/full_lora_step150.json"))
    sv_m = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/pilot_math500/static_vectors.pt"), map_location="cpu", weights_only=False)
    lora_m = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math_r8/checkpoint-150"), L, dev)
    rvec_m = to_resid_dict(sv_m["resid_mean"], L)
    mvec_m = sv_m["mod_mean"]

    bm, ntok, b_seq, _ = measure_condition_residuals(model, lin, L, seqs_m, mode="base")
    fm, _, _, f_r2 = measure_condition_residuals(model, lin, L, seqs_m, mode="lora", lora=lora_m, base_per_seq=b_seq)
    cm, _, _, c_r2 = measure_condition_residuals(model, lin, L, seqs_m, mode="cond_only", lora=lora_m, mod_vecs=mvec_m, base_per_seq=b_seq)
    fmr, _, _, fmr_r2 = measure_condition_residuals(model, lin, L, seqs_m, mode="full_minus_resid", lora=lora_m, resid_vecs=rvec_m, base_per_seq=b_seq)
    mbm, _, _, mb_r2 = measure_condition_residuals(model, lin, L, seqs_m, mode="mod_bias", mod_vecs=mvec_m, base_per_seq=b_seq)
    rsm, _, _, rs_r2 = measure_condition_residuals(model, lin, L, seqs_m, mode="resid", resid_vecs=rvec_m, base_per_seq=b_seq)

    seq_m = sequential_extract_resid(model, L, seqs_m, fm)
    sqm, _, _, sq_r2 = measure_condition_residuals(model, lin, L, seqs_m, mode="resid", resid_vecs=seq_m, base_per_seq=b_seq)
    seq_save["math500_s43"] = seq_m

    out["math500_s43"] = {
        "ntok": ntok,
        "full_lora_r2": f_r2,
        "cond_only": summarize_shift_vs_full(bm, fm, cm, L, c_r2),
        "full_minus_resid": summarize_shift_vs_full(bm, fm, fmr, L, fmr_r2),
        "base_plus_mod_bias": summarize_shift_vs_full(bm, fm, mbm, L, mb_r2),
        "base_plus_resid_steer": summarize_shift_vs_full(bm, fm, rsm, L, rs_r2),
        "base_plus_seq_resid": summarize_shift_vs_full(bm, fm, sqm, L, sq_r2),
    }
    print(f"    math full_r2={f_r2['pooled_r2']}/{f_r2['unweighted_r2']} | cond_only ratio={out['math500_s43']['cond_only']['mean_norm_ratio']} cos={out['math500_s43']['cond_only']['mean_cos']} r2={c_r2['pooled_r2']}/{c_r2['unweighted_r2']} | full-36v ratio={out['math500_s43']['full_minus_resid']['mean_norm_ratio']} cos={out['math500_s43']['full_minus_resid']['mean_cos']} | seq ratio={out['math500_s43']['base_plus_seq_resid']['mean_norm_ratio']} cos={out['math500_s43']['base_plus_seq_resid']['mean_cos']}", flush=True)

    # --- Task 3: countdown r=8 (Concern E overshoot + cond_only!) ---
    print("  [s1a] countdown r=8...", flush=True)
    # Use base or full countdown eval rows
    cnt_rows_path = os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_static_cond/eval/countdown__full_r8.json")
    if not os.path.exists(cnt_rows_path):
        # Fallback: find countdown json
        for fn in os.listdir(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_static_cond/eval")):
            if "countdown" in fn and "full" in fn:
                cnt_rows_path = os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_static_cond/eval", fn)
                break
    seqs_cnt = build_rg_seqs(tok, "countdown", cnt_rows_path)
    sv_sc = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_static_cond/static_vectors.pt"), map_location="cpu", weights_only=False)
    lora_cnt = load_lora_factors(os.path.join(ROOT, "experiments/countdown_lora/results/sft_rank_sweep/r8"), L, dev)
    rvec_cnt = to_resid_dict(sv_sc["resid_mean"]["countdown_r8|countdown"], L)
    mvec_cnt = sv_sc["mod_mean"]["countdown_r8"]

    bm, ntok, b_seq, _ = measure_condition_residuals(model, lin, L, seqs_cnt, mode="base")
    fm, _, _, f_r2 = measure_condition_residuals(model, lin, L, seqs_cnt, mode="lora", lora=lora_cnt, base_per_seq=b_seq)
    cm, _, _, c_r2 = measure_condition_residuals(model, lin, L, seqs_cnt, mode="cond_only", lora=lora_cnt, mod_vecs=mvec_cnt, base_per_seq=b_seq)
    fmr, _, _, fmr_r2 = measure_condition_residuals(model, lin, L, seqs_cnt, mode="full_minus_resid", lora=lora_cnt, resid_vecs=rvec_cnt, base_per_seq=b_seq)
    mbm, _, _, mb_r2 = measure_condition_residuals(model, lin, L, seqs_cnt, mode="mod_bias", mod_vecs=mvec_cnt, base_per_seq=b_seq)
    rsm, _, _, rs_r2 = measure_condition_residuals(model, lin, L, seqs_cnt, mode="resid", resid_vecs=rvec_cnt, base_per_seq=b_seq)
    out["countdown_r8"] = {
        "ntok": ntok,
        "full_lora_r2": f_r2,
        "cond_only": summarize_shift_vs_full(bm, fm, cm, L, c_r2),
        "full_minus_resid": summarize_shift_vs_full(bm, fm, fmr, L, fmr_r2),
        "base_plus_mod_bias": summarize_shift_vs_full(bm, fm, mbm, L, mb_r2),
        "base_plus_resid_steer": summarize_shift_vs_full(bm, fm, rsm, L, rs_r2),
    }
    print(f"    countdown resid_steer ratio={out['countdown_r8']['base_plus_resid_steer']['by_q_norm_ratio']} cos={out['countdown_r8']['base_plus_resid_steer']['mean_cos']} | mod_bias ratio={out['countdown_r8']['base_plus_mod_bias']['by_q_norm_ratio']} cos={out['countdown_r8']['base_plus_mod_bias']['mean_cos']} | cond_only ratio={out['countdown_r8']['cond_only']['mean_norm_ratio']} cos={out['countdown_r8']['cond_only']['mean_cos']}", flush=True)

    # --- Task 4: 4B Full-FT basic_arithmetic (Concern D & E overshoot!) ---
    print("  [s1a] 4B Full-FT basic_arithmetic...", flush=True)
    seqs_ar = build_rg_seqs(tok, "basic_arithmetic", os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_fullft_arith/eval/full_ft.json"))
    sv_ar = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/pilot_fullft_arith/static_vectors.pt"), map_location="cpu", weights_only=False)
    rvec_ar = to_resid_dict(sv_ar["resid_mean"], L)
    mvec_ar = sv_ar["mod_mean"]
    bm_ar, ntok_ar, b_seq_ar, _ = measure_condition_residuals(model, lin, L, seqs_ar, mode="base")
    mbm_ar, _, _, mb_r2_ar = measure_condition_residuals(model, lin, L, seqs_ar, mode="mod_bias", mod_vecs=mvec_ar, base_per_seq=b_seq_ar)
    rsm_ar, _, _, rs_r2_ar = measure_condition_residuals(model, lin, L, seqs_ar, mode="resid", resid_vecs=rvec_ar, base_per_seq=b_seq_ar)
    del model
    cleanup_gpu()

    # Load Full-FT model
    model_ft = AutoModelForCausalLM.from_pretrained(FULLFT_ARITH, torch_dtype=torch.bfloat16, device_map="cuda")
    model_ft.eval()
    lin_ft = get_linear_map(model_ft, L)
    fm_ar, _, _, f_r2_ar = measure_condition_residuals(model_ft, lin_ft, L, seqs_ar, mode="base", base_per_seq=b_seq_ar)
    # Full-FT minus resid_mean
    neg_rvec_ar = {l: -v for l, v in rvec_ar.items()}
    fmr_ar, _, _, fmr_r2_ar = measure_condition_residuals(model_ft, lin_ft, L, seqs_ar, mode="resid", resid_vecs=neg_rvec_ar, base_per_seq=b_seq_ar)
    # Full-FT cond_only (subtract mod_mean from Full-FT linear modules)
    neg_mvec_ar = {k: -v for k, v in mvec_ar.items()}
    cm_ar, _, _, c_r2_ar = measure_condition_residuals(model_ft, lin_ft, L, seqs_ar, mode="mod_bias", mod_vecs=neg_mvec_ar, base_per_seq=b_seq_ar)
    del model_ft
    cleanup_gpu()

    out["fullft_arith"] = {
        "ntok": ntok_ar,
        "full_ft_r2": f_r2_ar,
        "cond_only": summarize_shift_vs_full(bm_ar, fm_ar, cm_ar, L, c_r2_ar),
        "full_minus_resid": summarize_shift_vs_full(bm_ar, fm_ar, fmr_ar, L, fmr_r2_ar),
        "base_plus_mod_bias": summarize_shift_vs_full(bm_ar, fm_ar, mbm_ar, L, mb_r2_ar),
        "base_plus_resid_steer": summarize_shift_vs_full(bm_ar, fm_ar, rsm_ar, L, rs_r2_ar),
    }
    print(f"    fullft_arith full_r2={f_r2_ar['pooled_r2']}/{f_r2_ar['unweighted_r2']} | resid_steer ratio={out['fullft_arith']['base_plus_resid_steer']['by_q_norm_ratio']} cos={out['fullft_arith']['base_plus_resid_steer']['mean_cos']} | mod_bias ratio={out['fullft_arith']['base_plus_mod_bias']['by_q_norm_ratio']} | cond_only ratio={out['fullft_arith']['cond_only']['mean_norm_ratio']} | full-36v ratio={out['fullft_arith']['full_minus_resid']['mean_norm_ratio']} cos={out['fullft_arith']['full_minus_resid']['mean_cos']}", flush=True)

    torch.save(seq_save, seq_path)
    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[s1a] Saved {out_path} ({out['elapsed_s']}s)", flush=True)


# =====================================================================
# STAGE 1B: 7B (Qwen2.5-7B & OLMo-3-7B) cond_only + seq_resid + SmolLM3/StockQwen unw R2
# =====================================================================
def run_s1b(force=False):
    out_path = os.path.join(OUT_DIR, "s1b_cond_only_7b_and_unw.json")
    seq_path = os.path.join(OUT_DIR, "s1b_seq_resid_7b.pt")
    if os.path.exists(out_path) and os.path.exists(seq_path) and not force:
        print("[s1b] Already exists, skipping.", flush=True)
        return
    t0 = time.time()
    print("\n================ STAGE 1B: 7B cond_only + seq_resid + unweighted R2 ================", flush=True)
    out = {}
    seq_save = {}

    # 1. Stock Qwen2.5-7B MATH-500
    print("  [s1b] Stock Qwen2.5-7B MATH-500...", flush=True)
    tok = AutoTokenizer.from_pretrained(Q7_MODEL)
    model = AutoModelForCausalLM.from_pretrained(Q7_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    L = 28
    lin = get_linear_map(model, L)
    seqs = build_math_seqs_qwen25(tok, os.path.join(ROOT, "experiments/constant_nudge/results/qwen25_7b/pilot_math500/eval/full_lora.json"))
    sv = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/qwen25_7b/pilot_math500/static_vectors.pt"), map_location="cpu", weights_only=False)
    lora = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/qwen25_7b/math_r8"), L, dev)
    rvec = to_resid_dict(sv["resid_mean"], L)
    mvec = sv["mod_mean"]

    bm, ntok, b_seq, _ = measure_condition_residuals(model, lin, L, seqs, mode="base")
    fm, _, _, f_r2 = measure_condition_residuals(model, lin, L, seqs, mode="lora", lora=lora, base_per_seq=b_seq)
    cm, _, _, c_r2 = measure_condition_residuals(model, lin, L, seqs, mode="cond_only", lora=lora, mod_vecs=mvec, base_per_seq=b_seq)
    fmr, _, _, fmr_r2 = measure_condition_residuals(model, lin, L, seqs, mode="full_minus_resid", lora=lora, resid_vecs=rvec, base_per_seq=b_seq)
    mbm, _, _, mb_r2 = measure_condition_residuals(model, lin, L, seqs, mode="mod_bias", mod_vecs=mvec, base_per_seq=b_seq)
    rsm, _, _, rs_r2 = measure_condition_residuals(model, lin, L, seqs, mode="resid", resid_vecs=rvec, base_per_seq=b_seq)

    seq_q7 = sequential_extract_resid(model, L, seqs, fm)
    sqm, _, _, sq_r2 = measure_condition_residuals(model, lin, L, seqs, mode="resid", resid_vecs=seq_q7, base_per_seq=b_seq)
    seq_save["qwen25_7b_math500"] = seq_q7

    out["qwen25_7b_math500"] = {
        "ntok": ntok,
        "full_lora_r2": f_r2,
        "cond_only": summarize_shift_vs_full(bm, fm, cm, L, c_r2),
        "full_minus_resid": summarize_shift_vs_full(bm, fm, fmr, L, fmr_r2),
        "base_plus_mod_bias": summarize_shift_vs_full(bm, fm, mbm, L, mb_r2),
        "base_plus_resid_steer": summarize_shift_vs_full(bm, fm, rsm, L, rs_r2),
        "base_plus_seq_resid": summarize_shift_vs_full(bm, fm, sqm, L, sq_r2),
    }
    print(f"    Qwen2.5-7B cond_only ratio={out['qwen25_7b_math500']['cond_only']['mean_norm_ratio']} cos={out['qwen25_7b_math500']['cond_only']['mean_cos']} r2={c_r2['pooled_r2']}/{c_r2['unweighted_r2']} | full-28v ratio={out['qwen25_7b_math500']['full_minus_resid']['mean_norm_ratio']} | seq ratio={out['qwen25_7b_math500']['base_plus_seq_resid']['mean_norm_ratio']}", flush=True)
    del model
    cleanup_gpu()

    # 2. Stock OLMo-3-7B MATH-500
    print("  [s1b] Stock OLMo-3-7B MATH-500...", flush=True)
    tok = AutoTokenizer.from_pretrained(OLMO3_MODEL)
    model = AutoModelForCausalLM.from_pretrained(OLMO3_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    L = 32
    lin = get_linear_map(model, L)
    seqs = build_math_seqs_olmo3(tok, os.path.join(ROOT, "experiments/constant_nudge/results/olmo3_7b/pilot_math500/eval/full_lora.json"))
    sv = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/olmo3_7b/pilot_math500/static_vectors.pt"), map_location="cpu", weights_only=False)
    lora = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/olmo3_7b/math_r8"), L, dev)
    rvec = to_resid_dict(sv["resid_mean"], L)
    mvec = sv["mod_mean"]

    bm, ntok, b_seq, _ = measure_condition_residuals(model, lin, L, seqs, mode="base")
    fm, _, _, f_r2 = measure_condition_residuals(model, lin, L, seqs, mode="lora", lora=lora, base_per_seq=b_seq)
    cm, _, _, c_r2 = measure_condition_residuals(model, lin, L, seqs, mode="cond_only", lora=lora, mod_vecs=mvec, base_per_seq=b_seq)
    fmr, _, _, fmr_r2 = measure_condition_residuals(model, lin, L, seqs, mode="full_minus_resid", lora=lora, resid_vecs=rvec, base_per_seq=b_seq)
    mbm, _, _, mb_r2 = measure_condition_residuals(model, lin, L, seqs, mode="mod_bias", mod_vecs=mvec, base_per_seq=b_seq)
    rsm, _, _, rs_r2 = measure_condition_residuals(model, lin, L, seqs, mode="resid", resid_vecs=rvec, base_per_seq=b_seq)

    seq_o3 = sequential_extract_resid(model, L, seqs, fm)
    sqm, _, _, sq_r2 = measure_condition_residuals(model, lin, L, seqs, mode="resid", resid_vecs=seq_o3, base_per_seq=b_seq)
    seq_save["olmo3_7b_math500"] = seq_o3

    out["olmo3_7b_math500"] = {
        "ntok": ntok,
        "full_lora_r2": f_r2,
        "cond_only": summarize_shift_vs_full(bm, fm, cm, L, c_r2),
        "full_minus_resid": summarize_shift_vs_full(bm, fm, fmr, L, fmr_r2),
        "base_plus_mod_bias": summarize_shift_vs_full(bm, fm, mbm, L, mb_r2),
        "base_plus_resid_steer": summarize_shift_vs_full(bm, fm, rsm, L, rs_r2),
        "base_plus_seq_resid": summarize_shift_vs_full(bm, fm, sqm, L, sq_r2),
    }
    print(f"    OLMo-3-7B cond_only ratio={out['olmo3_7b_math500']['cond_only']['mean_norm_ratio']} cos={out['olmo3_7b_math500']['cond_only']['mean_cos']} r2={c_r2['pooled_r2']}/{c_r2['unweighted_r2']} | full-32v ratio={out['olmo3_7b_math500']['full_minus_resid']['mean_norm_ratio']} | seq ratio={out['olmo3_7b_math500']['base_plus_seq_resid']['mean_norm_ratio']}", flush=True)
    del model
    cleanup_gpu()

    # 3. Exact all-layer unweighted R^2_resid for SmolLM3-3B & Stock Qwen3-Inst (Table 1 uniformity)
    print("  [s1b] SmolLM3-3B exact all-layer unweighted R2...", flush=True)
    tok = AutoTokenizer.from_pretrained(SMOLLM3_MODEL)
    model = AutoModelForCausalLM.from_pretrained(SMOLLM3_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    L = 36
    lin = get_linear_map(model, L)
    seqs = build_rg_seqs(tok, "leg_counting", os.path.join(ROOT, "experiments/constant_nudge/results/smollm3/pilot_leg_counting/eval/full.json"))
    lora = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/smollm3/leg_counting_r8"), L, dev)
    _, ntok, b_seq, _ = measure_condition_residuals(model, lin, L, seqs, mode="base")
    _, _, _, f_r2 = measure_condition_residuals(model, lin, L, seqs, mode="lora", lora=lora, base_per_seq=b_seq)
    out["smollm3_leg_unw"] = {"ntok": ntok, "full_lora_r2": f_r2}
    print(f"    SmolLM3-3B R2 pooled={f_r2['pooled_r2']} unw={f_r2['unweighted_r2']} by_q={f_r2['by_q_unw_r2']}", flush=True)
    del model
    cleanup_gpu()

    print("  [s1b] Stock Qwen3-Inst exact all-layer unweighted R2...", flush=True)
    tok = AutoTokenizer.from_pretrained(STOCK_QWEN_INST)
    model = AutoModelForCausalLM.from_pretrained(STOCK_QWEN_INST, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    L = 36
    lin = get_linear_map(model, L)
    seqs = build_rg_seqs(tok, "leg_counting", os.path.join(ROOT, "experiments/constant_nudge/results/stock_qwen/pilot_leg_counting/eval/full_lora.json"))
    lora = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/stock_qwen/leg_counting_r8"), L, dev)
    _, ntok, b_seq, _ = measure_condition_residuals(model, lin, L, seqs, mode="base")
    _, _, _, f_r2 = measure_condition_residuals(model, lin, L, seqs, mode="lora", lora=lora, base_per_seq=b_seq)
    out["stock_qwen_inst_leg_unw"] = {"ntok": ntok, "full_lora_r2": f_r2}
    print(f"    Stock Qwen3-Inst Leg R2 pooled={f_r2['pooled_r2']} unw={f_r2['unweighted_r2']} by_q={f_r2['by_q_unw_r2']}", flush=True)
    del model
    cleanup_gpu()

    torch.save(seq_save, seq_path)
    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[s1b] Saved {out_path} ({out['elapsed_s']}s)", flush=True)


# =====================================================================
# 2-SHOT PROMPT HELPERS (Concern H)
# =====================================================================
LEG_2SHOT = (
    "Here are two examples of careful step-by-step counting:\n\n"
    "Example 1:\n"
    "Question: How many legs are there in total if you have 2 chickens, 1 dog, and 3 spiders?\n"
    "Solution:\n"
    "- 2 chickens x 2 legs = 4 legs (running total: 4)\n"
    "- 1 dog x 4 legs = 4 legs (running total: 4 + 4 = 8)\n"
    "- 3 spiders x 8 legs = 24 legs (running total: 8 + 24 = 32)\n"
    "<answer>32</answer>\n\n"
    "Example 2:\n"
    "Question: How many legs are there in total if you have 3 snakes, 2 cows, and 1 ant?\n"
    "Solution:\n"
    "- 3 snakes x 0 legs = 0 legs (running total: 0)\n"
    "- 2 cows x 4 legs = 8 legs (running total: 0 + 8 = 8)\n"
    "- 1 ant x 6 legs = 6 legs (running total: 8 + 6 = 14)\n"
    "<answer>14</answer>\n\n"
    "Now solve this problem using the same running-total format:\n"
)

ARITH_2SHOT = (
    "Here are two examples of step-by-step arithmetic evaluation:\n\n"
    "Example 1:\n"
    "Question: Calculate 14 + 3 * (8 - 2) - 5.\n"
    "Solution:\n"
    "First evaluate parentheses: 8 - 2 = 6.\n"
    "Multiply: 3 * 6 = 18.\n"
    "Add and subtract left to right: 14 + 18 = 32; 32 - 5 = 27.\n"
    "<answer>27</answer>\n\n"
    "Example 2:\n"
    "Question: Calculate (25 - 9) * 2 + 11.\n"
    "Solution:\n"
    "Parentheses: 25 - 9 = 16.\n"
    "Multiply: 16 * 2 = 32.\n"
    "Add: 32 + 11 = 43.\n"
    "<answer>43</answer>\n\n"
    "Now solve this problem:\n"
)

MATH_2SHOT_TAG = (
    "Here are two examples of concise, accurate math solutions:\n\n"
    "Example 1:\n"
    "Problem: If $3x + 5 = 20$, what is $x^2 - 1$?\n"
    "Solution: Solving $3x + 5 = 20$ gives $3x = 15$, so $x = 5$. Then $x^2 - 1 = 25 - 1 = 24$.\n"
    "<answer>24</answer>\n\n"
    "Example 2:\n"
    "Problem: What is the sum of the positive divisors of 12?\n"
    "Solution: The positive divisors of 12 are 1, 2, 3, 4, 6, and 12. Their sum is $1+2+3+4+6+12 = 28$.\n"
    "<answer>28</answer>\n\n"
    "Now solve the following problem concisely:\n"
)

MATH_2SHOT_BOXED = (
    "Here are two examples of concise, accurate math solutions:\n\n"
    "Example 1:\n"
    "Problem: If $3x + 5 = 20$, what is $x^2 - 1$?\n"
    "Solution: Solving $3x + 5 = 20$ gives $3x = 15$, so $x = 5$. Then $x^2 - 1 = 25 - 1 = 24$. The answer is \\boxed{24}.\n\n"
    "Example 2:\n"
    "Problem: What is the sum of the positive divisors of 12?\n"
    "Solution: The positive divisors of 12 are 1, 2, 3, 4, 6, and 12. Their sum is $1+2+3+4+6+12 = 28$. The answer is \\boxed{28}.\n\n"
    "Now solve the following problem concisely and put your final answer in \\boxed{}:\n"
)


def get_vllm_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "model") and hasattr(model.model.model, "layers"):
        return model.model.model.layers
    raise AttributeError(f"Cannot find layers on {type(model)}")


def install_vllm_resid_hooks(llm, vecs, sign=1.0, scale=1.0):
    def _setup(model):
        if hasattr(model, "_w4_handles"):
            for h in model._w4_handles:
                h.remove()
        model._w4_handles = []
        if vecs is None:
            return
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        layers = get_vllm_layers(model)
        for l, v_cpu in sorted(vecs.items()):
            v = (v_cpu.float() * (sign * scale)).to(dev, dtype=dtype)
            def mk(v=v):
                def h(mod, inp, out):
                    if isinstance(out, tuple):
                        return (out[0] + v,) + out[1:]
                    return out + v
                return h
            model._w4_handles.append(layers[int(l)].register_forward_hook(mk()))
    llm.apply_model(_setup)


def make_rand_like(vecs_dict, seed=12345):
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for l, v in sorted(vecs_dict.items()):
        v = v.float()
        r = torch.randn(v.shape, generator=gen)
        r *= v.norm() / (r.norm() + 1e-12)
        out[int(l)] = r
    return out


# =====================================================================
# STAGE 2A: vLLM Qwen3-4B (Base+seq_resid, Full-rand s42/s44, 2-shot baselines)
# =====================================================================
def run_s2a(force=False):
    out_path = os.path.join(OUT_DIR, "s2a_vllm_qwen4b.json")
    if os.path.exists(out_path) and not force:
        print("[s2a] Already exists, skipping.", flush=True)
        return
    t0 = time.time()
    print("\n================ STAGE 2A: vLLM Qwen3-4B (seq_resid + Full-rand s42/s44 + 2-shot) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(SFT_BASE)
    seq_vecs = torch.load(os.path.join(OUT_DIR, "s1a_seq_resid_qwen4b.pt"), map_location="cpu", weights_only=False)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=SFT_BASE, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.88, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    sp_rg = SamplingParams(temperature=0.1, max_tokens=1024, seed=9999)
    out = {}

    # 1. Base + seq_resid on leg_counting s43 (N=200)
    ds_leg = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items_leg = [ds_leg[i] for i in range(200)]
    prompts_leg = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_leg
    ]
    install_vllm_resid_hooks(llm, seq_vecs["leg_counting_s43"], sign=1.0, scale=1.0)
    outs = llm.generate(prompts_leg, sp_rg, use_tqdm=False)
    m, rows = elv.score("leg_counting", ds_leg, items_leg, [o.outputs[0].text for o in outs])
    cut = sum(int(o.outputs[0].finish_reason == "length") for o in outs) / 200
    out["leg_s43_seq_resid"] = {"acc": round(m["acc"], 4), "format_rate": round(m["format_rate"], 4), "cutoff_rate": round(cut, 4)}
    print(f"  [s2a] leg_s43 Base+seq_resid: acc={m['acc']:.4f} fmt={m['format_rate']:.3f}", flush=True)

    # 2. Full - rand on leg_counting seeds 42 and 44 (Concern E: completes all 3 seeds!)
    for seed_idx, (seed_name, adapter_sub) in enumerate([("42", "r8_s42"), ("44", "r8_s44")], start=1):
        sv_s = torch.load(os.path.join(ROOT, f"experiments/constant_nudge/results/geometry/multiseed/leg_counting/s{seed_name}_static_vectors.pt"), map_location="cpu", weights_only=False)
        rvec_s = to_resid_dict(sv_s["resid_mean"], 36)
        rand_s = make_rand_like(rvec_s, seed=12345 + int(seed_name))
        lreq = LoRARequest(f"leg_s{seed_name}", seed_idx, os.path.join(ROOT, f"experiments/constant_nudge/results/leg_counting_clean/{adapter_sub}"))
        install_vllm_resid_hooks(llm, rand_s, sign=-1.0, scale=1.0)
        outs = llm.generate(prompts_leg, sp_rg, lora_request=lreq, use_tqdm=False)
        m, rows = elv.score("leg_counting", ds_leg, items_leg, [o.outputs[0].text for o in outs])
        cut = sum(int(o.outputs[0].finish_reason == "length") for o in outs) / 200
        # Compare vs full_lora and full_minus_resid
        full_rows = load_rows_any(os.path.join(ROOT, f"experiments/constant_nudge/results/geometry/multiseed/leg_counting/s{seed_name}_full_lora.json"))
        fmr_rows = load_rows_any(os.path.join(ROOT, f"experiments/constant_nudge/results/geometry/multiseed/leg_counting/s{seed_name}_full_minus_resid.json"))
        corr_rand = [bool(r["correct"]) for r in rows]
        corr_full = [bool(r.get("correct", r.get("score", 0) >= 0.5)) for r in full_rows]
        corr_fmr = [bool(r.get("correct", r.get("score", 0) >= 0.5)) for r in fmr_rows]
        out[f"leg_s{seed_name}_full_minus_rand"] = {
            "acc": round(m["acc"], 4),
            "format_rate": round(m["format_rate"], 4),
            "cutoff_rate": round(cut, 4),
            "vs_full": mcnemar_exact(corr_full, corr_rand),
            "full_minus_36v_vs_full_minus_rand": mcnemar_exact(corr_rand, corr_fmr),
        }
        print(f"  [s2a] leg_s{seed_name} Full-rand: acc={m['acc']:.4f} (vs full p={out[f'leg_s{seed_name}_full_minus_rand']['vs_full']['p_exact']:.3g}, vs full-36v p={out[f'leg_s{seed_name}_full_minus_rand']['full_minus_36v_vs_full_minus_rand']['p_exact']:.3g})", flush=True)

    # 3. 2-shot prompt baselines (Concern H) on Qwen3-4B base: leg_counting, basic_arithmetic, MATH-500
    install_vllm_resid_hooks(llm, None)

    prompts_leg_2s = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": LEG_2SHOT + it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_leg
    ]
    outs = llm.generate(prompts_leg_2s, sp_rg, use_tqdm=False)
    m, _ = elv.score("leg_counting", ds_leg, items_leg, [o.outputs[0].text for o in outs])
    cut = sum(int(o.outputs[0].finish_reason == "length") for o in outs) / 200
    out["twoshot_qwen4b_leg"] = {"acc": round(m["acc"], 4), "format_rate": round(m["format_rate"], 4), "cutoff_rate": round(cut, 4)}
    print(f"  [s2a] 2-shot Qwen3-4B leg_counting: acc={m['acc']:.4f} fmt={m['format_rate']:.3f}", flush=True)

    ds_ar = reasoning_gym.create_dataset("basic_arithmetic", size=200, seed=9999)
    items_ar = [ds_ar[i] for i in range(200)]
    prompts_ar_2s = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": ARITH_2SHOT + it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_ar
    ]
    outs = llm.generate(prompts_ar_2s, sp_rg, use_tqdm=False)
    m, _ = elv.score("basic_arithmetic", ds_ar, items_ar, [o.outputs[0].text for o in outs])
    cut = sum(int(o.outputs[0].finish_reason == "length") for o in outs) / 200
    out["twoshot_qwen4b_arith"] = {"acc": round(m["acc"], 4), "format_rate": round(m["format_rate"], 4), "cutoff_rate": round(cut, 4)}
    print(f"  [s2a] 2-shot Qwen3-4B basic_arithmetic: acc={m['acc']:.4f} fmt={m['format_rate']:.3f}", flush=True)

    # 4. MATH-500 (N=500): Base+seq_resid AND 2-shot baseline (using pm.run_vllm_eval for identical decoding)
    items_m, prompts_m = pm.load_math500(tok, n=500)
    install_vllm_resid_hooks(llm, seq_vecs["math500_s43"], sign=1.0, scale=1.0)
    m_seq, _ = pm.run_vllm_eval(llm, items_m, prompts_m, max_tokens=1536)
    m_seq["acc_given_fmt"] = round(m_seq["acc"] / max(m_seq["format_rate"], 1e-9), 4)
    out["math500_s43_seq_resid"] = m_seq
    print(f"  [s2a] MATH-500 s43 Base+seq_resid: acc={m_seq['acc']:.4f} fmt={m_seq['format_rate']:.3f} cut={m_seq['cutoff_rate']:.3f}", flush=True)

    install_vllm_resid_hooks(llm, None)
    prompts_m_2s = [
        tok.apply_chat_template(
            [{"role": "system", "content": pm.SYS_PROMPT}, {"role": "user", "content": MATH_2SHOT_TAG + it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_m
    ]
    m_2s, _ = pm.run_vllm_eval(llm, items_m, prompts_m_2s, max_tokens=1536)
    m_2s["acc_given_fmt"] = round(m_2s["acc"] / max(m_2s["format_rate"], 1e-9), 4)
    out["twoshot_qwen4b_math500"] = m_2s
    print(f"  [s2a] 2-shot Qwen3-4B MATH-500: acc={m_2s['acc']:.4f} fmt={m_2s['format_rate']:.3f} cut={m_2s['cutoff_rate']:.3f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[s2a] Saved {out_path} ({out['elapsed_s']}s)", flush=True)


# =====================================================================
# STAGE 2B: vLLM Stock Qwen2.5-7B (Base+seq_resid + 2-shot baseline, MATH-500 N=500)
# =====================================================================
def run_s2b(force=False):
    out_path = os.path.join(OUT_DIR, "s2b_vllm_qwen25_7b.json")
    if os.path.exists(out_path) and not force:
        print("[s2b] Already exists, skipping.", flush=True)
        return
    t0 = time.time()
    print("\n================ STAGE 2B: vLLM Qwen2.5-7B (seq_resid + 2-shot, N=500) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(Q7_MODEL)
    seq_vecs = torch.load(os.path.join(OUT_DIR, "s1b_seq_resid_7b.pt"), map_location="cpu", weights_only=False)
    items, prompts = p7.load_math500(tok, n=500)

    from vllm import LLM
    llm = LLM(
        model=Q7_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.88, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    out = {}

    install_vllm_resid_hooks(llm, seq_vecs["qwen25_7b_math500"], sign=1.0, scale=1.0)
    m, _ = p7.run_eval(llm, items, prompts)
    out["qwen25_7b_seq_resid"] = m
    print(f"  [s2b] Qwen2.5-7B Base+seq_resid: acc={m['acc']:.4f} box={m['boxed_rate']:.3f} cut={m['cutoff_rate']:.3f}", flush=True)

    install_vllm_resid_hooks(llm, None)
    prompts_2s = [
        tok.apply_chat_template(
            [{"role": "system", "content": p7.SYS_PROMPT}, {"role": "user", "content": MATH_2SHOT_BOXED + it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items
    ]
    m2, _ = p7.run_eval(llm, items, prompts_2s)
    out["twoshot_qwen25_7b_math500"] = m2
    print(f"  [s2b] 2-shot Qwen2.5-7B MATH-500: acc={m2['acc']:.4f} box={m2['boxed_rate']:.3f} cut={m2['cutoff_rate']:.3f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[s2b] Saved {out_path} ({out['elapsed_s']}s)", flush=True)


# =====================================================================
# STAGE 2C: vLLM Stock OLMo-3-7B (Base+seq_resid + 2-shot baseline, MATH-500 N=500)
# =====================================================================
def run_s2c(force=False):
    out_path = os.path.join(OUT_DIR, "s2c_vllm_olmo3_7b.json")
    if os.path.exists(out_path) and not force:
        print("[s2c] Already exists, skipping.", flush=True)
        return
    t0 = time.time()
    print("\n================ STAGE 2C: vLLM OLMo-3-7B (seq_resid + 2-shot, N=500) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(OLMO3_MODEL)
    seq_vecs = torch.load(os.path.join(OUT_DIR, "s1b_seq_resid_7b.pt"), map_location="cpu", weights_only=False)
    items, prompts = po3.load_math500(tok, n=500)

    from vllm import LLM
    llm = LLM(
        model=OLMO3_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.88, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    out = {}

    install_vllm_resid_hooks(llm, seq_vecs["olmo3_7b_math500"], sign=1.0, scale=1.0)
    m, _ = po3.run_eval(llm, items, prompts)
    out["olmo3_7b_seq_resid"] = m
    print(f"  [s2c] OLMo-3-7B Base+seq_resid: acc={m['acc']:.4f} box={m['boxed_rate']:.3f} cut={m['cutoff_rate']:.3f}", flush=True)

    install_vllm_resid_hooks(llm, None)
    prompts_2s = [
        (
            "Question: If 3x + 5 = 20, what is x^2 - 1?\n"
            "Solve concisely without rambling. End with \\boxed{answer}.\n"
            "Answer: Let's solve this concisely.\n"
            "From 3x + 5 = 20 we get 3x = 15, so x = 5. Then x^2 - 1 = 25 - 1 = 24. \\boxed{24}\n\n"
            "Question: What is the sum of the positive divisors of 12?\n"
            "Solve concisely without rambling. End with \\boxed{answer}.\n"
            "Answer: Let's solve this concisely.\n"
            "The positive divisors of 12 are 1, 2, 3, 4, 6, 12. Their sum is 1+2+3+4+6+12 = 28. \\boxed{28}\n\n"
            + p
        )
        for p in prompts
    ]
    m2, _ = po3.run_eval(llm, items, prompts_2s)
    out["twoshot_olmo3_7b_math500"] = m2
    print(f"  [s2c] 2-shot OLMo-3-7B MATH-500: acc={m2['acc']:.4f} box={m2['boxed_rate']:.3f} cut={m2['cutoff_rate']:.3f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[s2c] Saved {out_path} ({out['elapsed_s']}s)", flush=True)


# =====================================================================
# STAGE 3: Unrelated-Text SFT LoRA Null (Concern F) — Train + Extract (HF)
# =====================================================================
def compute_lora_fro_norm(lora_dict):
    tot = 0.0
    for (l, m), (A, B) in lora_dict.items():
        # ||B @ A||_F^2 = tr((B^T B) (A A^T)) — fast exact O(r^2 (d_in + d_out))!
        btb = B.T @ B
        aat = A @ A.T
        tot += (btb * aat).sum().item()
    return math.sqrt(max(tot, 0.0))


def extract_mod_and_resid_r2(model, lin, num_layers, seqs, lora_dict):
    """Extract mod_R2, mod_mean, resid_R2 (pooled & unweighted), resid_mean for a LoRA dict on HF."""
    dev = next(model.parameters()).device
    cur_mask = [None]
    # 1. Base pass + compute LoRA module deltas analytically from base inputs!
    mod_sums = {k: None for k in lin}
    mod_sq = {k: 0.0 for k in lin}
    base_per_seq = [[] for _ in range(num_layers)]
    handles = []

    for (l, m), sub in lin.items():
        A, B = lora_dict[(l, m)]
        def mk_m(k=(l, m), A=A, B=B):
            def h(mod, inp, out):
                x = inp[0][0][cur_mask[0]].float()
                d = (x @ A.T) @ B.T
                s = d.double().sum(0)
                mod_sums[k] = s if mod_sums[k] is None else mod_sums[k] + s
                mod_sq[k] += d.double().pow(2).sum().item()
            return h
        handles.append(sub.register_forward_hook(mk_m()))

    for l, layer in enumerate(model.model.layers):
        def mk_l(l=l):
            def h(mod, inp, out):
                h_out = out[0] if isinstance(out, tuple) else out
                base_per_seq[l].append(h_out[0][cur_mask[0]].float().cpu())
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

    mod_mean = {}
    tot_msq, tot_dsq = 0.0, 0.0
    for k in lin:
        mu = mod_sums[k] / ntok
        mod_mean[k] = mu.float().cpu()
        tot_msq += mu.pow(2).sum().item()
        tot_dsq += mod_sq[k] / ntok
    mod_r2 = tot_msq / (tot_dsq + 1e-12)

    # 2. LoRA pass for exact resid_R2 and resid_mean
    fm, _, _, r2_info = measure_condition_residuals(model, lin, num_layers, seqs, mode="lora", lora=lora_dict, base_per_seq=base_per_seq)
    bm = {l: torch.cat(base_per_seq[l], dim=0).mean(0).float().cpu() for l in range(num_layers)}
    resid_mean = {l: (fm[l] - bm[l]).float().cpu() for l in range(num_layers)}

    return {
        "ntok": ntok,
        "mod_r2": round(mod_r2, 4),
        "resid_r2": r2_info,
        "mod_mean": mod_mean,
        "resid_mean": resid_mean,
    }


def cosine_by_q(vecs_a, vecs_b, num_layers):
    coss = []
    for l in range(num_layers):
        a = vecs_a[l].float()
        b = vecs_b[l].float()
        coss.append(float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)))
    qsz = num_layers // 4
    return {
        "mean": round(statistics.mean(coss), 3),
        "by_q": [round(statistics.mean(coss[i*qsz:(i+1)*qsz]), 3) for i in range(4)],
    }


def run_s3(force=False):
    out_path = os.path.join(OUT_DIR, "s3_unrelated_sft_null.json")
    adapter_dir = os.path.join(OUT_DIR, "unrelated_sft_lora")
    vec_path = os.path.join(OUT_DIR, "unrelated_sft_vectors.pt")
    if os.path.exists(out_path) and os.path.exists(vec_path) and not force:
        print("[s3] Already exists, skipping.", flush=True)
        return
    t0 = time.time()
    print("\n================ STAGE 3: Unrelated-Text SFT LoRA Null (WikiText-2, Concern F) ================", flush=True)

    tok = AutoTokenizer.from_pretrained(SFT_BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Load 160 clean non-math Wikipedia paragraphs
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    paras = []
    for ex in ds:
        txt = ex["text"].strip()
        if len(txt) >= 300 and not txt.startswith("=") and ("equation" not in txt.lower()):
            paras.append(txt)
        if len(paras) >= 160:
            break
    print(f"  [s3] Loaded {len(paras)} unrelated WikiText-2 paragraphs", flush=True)

    from peft import LoraConfig, get_peft_model
    model = AutoModelForCausalLM.from_pretrained(SFT_BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    lcfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.0)
    model.train()

    losses = []
    torch.manual_seed(43)
    for step in range(1, 101):
        opt.zero_grad()
        step_loss = 0.0
        for mb in range(4):  # batch size 4 -> 400 examples across 100 steps
            idx = ((step - 1) * 4 + mb) % len(paras)
            enc = tok(paras[idx], truncation=True, max_length=384, return_tensors="pt").to("cuda")
            out_m = model(**enc, labels=enc["input_ids"])
            loss = out_m.loss / 4.0
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_loss)
        if step in (1, 25, 50, 75, 100):
            print(f"    [s3 train] step {step:3d}/100 loss={step_loss:.4f}", flush=True)

    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    del model, opt
    cleanup_gpu()

    # Now extract on fresh eval model for BOTH raw norm and Frobenius-norm-matched to GRPO!
    model = AutoModelForCausalLM.from_pretrained(SFT_BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    L = 36
    lin = get_linear_map(model, L)

    lora_unrel = load_lora_factors(adapter_dir, L, dev)
    lora_grpo_leg = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/leg_counting_clean/r8"), L, dev)
    lora_grpo_math = load_lora_factors(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math_r8/checkpoint-150"), L, dev)

    fro_unrel = compute_lora_fro_norm(lora_unrel)
    fro_leg = compute_lora_fro_norm(lora_grpo_leg)
    fro_math = compute_lora_fro_norm(lora_grpo_math)
    print(f"  [s3] Frobenius norms: unrelated_sft={fro_unrel:.3f}, grpo_leg={fro_leg:.3f}, grpo_math={fro_math:.3f}", flush=True)

    # Also build norm-matched copy scaled to grpo_leg norm
    scale_to_leg = fro_leg / (fro_unrel + 1e-12)
    lora_unrel_matched = {k: (A, B * scale_to_leg) for k, (A, B) in lora_unrel.items()}

    sv_grpo_leg = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_static_vectors.pt"), map_location="cpu", weights_only=False)
    sv_grpo_math = torch.load(os.path.join(ROOT, "experiments/constant_nudge/results/real_math/pilot_math500/static_vectors.pt"), map_location="cpu", weights_only=False)
    rvec_grpo_leg = to_resid_dict(sv_grpo_leg["resid_mean"], L)
    rvec_grpo_math = to_resid_dict(sv_grpo_math["resid_mean"], L)

    seqs_leg = build_rg_seqs(tok, "leg_counting", os.path.join(ROOT, "experiments/constant_nudge/results/geometry/multiseed/leg_counting/s43_full_lora.json"))
    seqs_math = build_math_seqs_qwen4b(tok, os.path.join(ROOT, "experiments/constant_nudge/results/real_math/math500_full/full_lora_step150.json"))

    ext_leg_raw = extract_mod_and_resid_r2(model, lin, L, seqs_leg, lora_unrel)
    ext_leg_match = extract_mod_and_resid_r2(model, lin, L, seqs_leg, lora_unrel_matched)
    ext_math_raw = extract_mod_and_resid_r2(model, lin, L, seqs_math, lora_unrel)

    cos_leg_raw = cosine_by_q(ext_leg_raw["resid_mean"], rvec_grpo_leg, L)
    cos_leg_match = cosine_by_q(ext_leg_match["resid_mean"], rvec_grpo_leg, L)
    cos_math_raw = cosine_by_q(ext_math_raw["resid_mean"], rvec_grpo_math, L)

    print(f"  [s3 leg raw]   mod_R2={ext_leg_raw['mod_r2']} resid_R2={ext_leg_raw['resid_r2']['pooled_r2']}/{ext_leg_raw['resid_r2']['unweighted_r2']} cos_vs_GRPO={cos_leg_raw}", flush=True)
    print(f"  [s3 leg match] mod_R2={ext_leg_match['mod_r2']} resid_R2={ext_leg_match['resid_r2']['pooled_r2']}/{ext_leg_match['resid_r2']['unweighted_r2']} cos_vs_GRPO={cos_leg_match}", flush=True)
    print(f"  [s3 math raw]  mod_R2={ext_math_raw['mod_r2']} resid_R2={ext_math_raw['resid_r2']['pooled_r2']}/{ext_math_raw['resid_r2']['unweighted_r2']} cos_vs_GRPO={cos_math_raw}", flush=True)

    torch.save({
        "leg_raw": {"mod_mean": ext_leg_raw["mod_mean"], "resid_mean": ext_leg_raw["resid_mean"]},
        "math_raw": {"mod_mean": ext_math_raw["mod_mean"], "resid_mean": ext_math_raw["resid_mean"]},
    }, vec_path)

    out = {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1, 160 non-math paragraphs)",
        "steps": 100, "lr": 5e-5, "batch_size": 4,
        "loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4),
        "fro_norms": {
            "unrelated_sft_raw": round(fro_unrel, 4),
            "grpo_leg_s43": round(fro_leg, 4),
            "grpo_math_s43": round(fro_math, 4),
            "scale_to_match_leg": round(scale_to_leg, 4),
        },
        "on_leg_counting_raw": {
            "ntok": ext_leg_raw["ntok"], "mod_r2": ext_leg_raw["mod_r2"],
            "resid_r2": ext_leg_raw["resid_r2"], "cos_vs_grpo_leg": cos_leg_raw,
        },
        "on_leg_counting_norm_matched": {
            "ntok": ext_leg_match["ntok"], "mod_r2": ext_leg_match["mod_r2"],
            "resid_r2": ext_leg_match["resid_r2"], "cos_vs_grpo_leg": cos_leg_match,
        },
        "on_math500_raw": {
            "ntok": ext_math_raw["ntok"], "mod_r2": ext_math_raw["mod_r2"],
            "resid_r2": ext_math_raw["resid_r2"], "cos_vs_grpo_math": cos_math_raw,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[s3] Saved {out_path} ({out['elapsed_s']}s)", flush=True)


# =====================================================================
# STAGE 4: Unrelated-Text SFT LoRA Causal Eval (vLLM)
# =====================================================================
def install_vllm_mod_bias_qwen3(llm, mod_mean, sign=1.0):
    def _setup(model):
        if hasattr(model, "_w4_handles"):
            for h in model._w4_handles:
                h.remove()
        model._w4_handles = []
        if mod_mean is None:
            return
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        for l, layer in enumerate(model.model.layers):
            q = mod_mean[(l, "self_attn.q_proj")].to(dev, dtype=dtype) * sign
            k = mod_mean[(l, "self_attn.k_proj")].to(dev, dtype=dtype) * sign
            v = mod_mean[(l, "self_attn.v_proj")].to(dev, dtype=dtype) * sign
            qkv = torch.cat([q, k, v], dim=0)
            o = mod_mean[(l, "self_attn.o_proj")].to(dev, dtype=dtype) * sign
            g = mod_mean[(l, "mlp.gate_proj")].to(dev, dtype=dtype) * sign
            u = mod_mean[(l, "mlp.up_proj")].to(dev, dtype=dtype) * sign
            gu = torch.cat([g, u], dim=0)
            dn = mod_mean[(l, "mlp.down_proj")].to(dev, dtype=dtype) * sign

            def mk(vec):
                def h(mod, inp, out):
                    if isinstance(out, tuple):
                        return (out[0] + vec,) + out[1:]
                    return out + vec
                return h
            model._w4_handles.append(layer.self_attn.qkv_proj.register_forward_hook(mk(qkv)))
            model._w4_handles.append(layer.self_attn.o_proj.register_forward_hook(mk(o)))
            model._w4_handles.append(layer.mlp.gate_up_proj.register_forward_hook(mk(gu)))
            model._w4_handles.append(layer.mlp.down_proj.register_forward_hook(mk(dn)))
    llm.apply_model(_setup)


def run_s4(force=False):
    out_path = os.path.join(OUT_DIR, "s4_unrelated_sft_eval.json")
    if os.path.exists(out_path) and not force:
        print("[s4] Already exists, skipping.", flush=True)
        return
    t0 = time.time()
    print("\n================ STAGE 4: Unrelated-Text SFT Causal Eval (vLLM) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(SFT_BASE)
    vecs = torch.load(os.path.join(OUT_DIR, "unrelated_sft_vectors.pt"), map_location="cpu", weights_only=False)
    adapter_dir = os.path.join(OUT_DIR, "unrelated_sft_lora")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(
        model=SFT_BASE, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.88, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    lreq = LoRARequest("unrel_sft", 1, adapter_dir)
    sp = SamplingParams(temperature=0.1, max_tokens=1024, seed=9999)
    out = {}

    # Leg counting (N=200)
    ds_leg = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items_leg = [ds_leg[i] for i in range(200)]
    prompts_leg = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        ) for it in items_leg
    ]
    out["leg_counting"] = {}
    for name, mode, req in [
        ("full_unrelated_sft", None, lreq),
        ("unrelated_mod_bias", "mod", None),
        ("unrelated_resid_steer", "resid", None),
    ]:
        if mode == "mod":
            install_vllm_mod_bias_qwen3(llm, vecs["leg_raw"]["mod_mean"])
        elif mode == "resid":
            install_vllm_resid_hooks(llm, vecs["leg_raw"]["resid_mean"])
        else:
            install_vllm_resid_hooks(llm, None)
        outs = llm.generate(prompts_leg, sp, lora_request=req, use_tqdm=False)
        m, _ = elv.score("leg_counting", ds_leg, items_leg, [o.outputs[0].text for o in outs])
        out["leg_counting"][name] = {"acc": round(m["acc"], 4), "format_rate": round(m["format_rate"], 4)}
        print(f"  [s4 leg] {name:24s} acc={m['acc']:.4f} fmt={m['format_rate']:.3f}", flush=True)

    # MATH-500 (N=200)
    items_m, prompts_m = pm.load_math500(tok, n=200)
    out["math500_n200"] = {}
    for name, mode, req in [
        ("full_unrelated_sft", None, lreq),
        ("unrelated_mod_bias", "mod", None),
        ("unrelated_resid_steer", "resid", None),
    ]:
        if mode == "mod":
            install_vllm_mod_bias_qwen3(llm, vecs["math_raw"]["mod_mean"])
        elif mode == "resid":
            install_vllm_resid_hooks(llm, vecs["math_raw"]["resid_mean"])
        else:
            install_vllm_resid_hooks(llm, None)
        m_res, _ = pm.run_vllm_eval(llm, items_m, prompts_m, max_tokens=1536, lora_req=req)
        out["math500_n200"][name] = m_res
        print(f"  [s4 math200] {name:24s} acc={m_res['acc']:.4f} fmt={m_res['format_rate']:.3f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[s4] Saved {out_path} ({out['elapsed_s']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=[
        "s1a_cond_only_qwen4b", "s1b_cond_only_7b",
        "s2a_vllm_qwen4b", "s2b_vllm_qwen25_7b", "s2c_vllm_olmo3_7b",
        "s3_unrelated_sft", "s4_unrelated_sft_eval",
    ])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    fn = {
        "s1a_cond_only_qwen4b": run_s1a,
        "s1b_cond_only_7b": run_s1b,
        "s2a_vllm_qwen4b": run_s2a,
        "s2b_vllm_qwen25_7b": run_s2b,
        "s2c_vllm_olmo3_7b": run_s2c,
        "s3_unrelated_sft": run_s3,
        "s4_unrelated_sft_eval": run_s4,
    }[args.stage]
    fn(force=args.force)


if __name__ == "__main__":
    main()
