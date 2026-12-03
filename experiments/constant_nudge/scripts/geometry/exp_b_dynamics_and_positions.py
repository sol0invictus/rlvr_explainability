"""Experiment B: Training Dynamics (leg_counting steps 50..250) + Token-Position Ablations.

Part B1 — Dynamics across leg_counting_clean/r8 checkpoints (50, 100, 150, 200, 250):
  - Weight delta ||dW||_F, module R^2_const, residual R^2_const, static bias norms
  - Directional lock-in: cos(Delta_h(t), Delta_h(150/250)), cos(mu_mod(t), mu_mod(150/250)),
    cos(dW(t), dW(150/250))
  - Causal static_mod_bias & resid_steer_all at step 50, 150, 250 (N=200)

Part B2 — Surgical Token-Position Ablations (vLLM in-process eager hooks):
  Tests WHEN during generation the constant nudge acts:
    - all          : prefill + all decode steps
    - prefill_only : prompt prefill ONLY (0 steering during generation)
    - decode_only  : generation ONLY (0 steering during prompt prefill)
    - first_16_gen : generation steps 1..16 only
    - first_32_gen : generation steps 1..32 only
    - first_64_gen : generation steps 1..64 only
    - after_32_gen : generation steps > 32 only
  Run on:
    1) Full-FT basic_arithmetic (N=200, resid_steer_all)
    2) LoRA r8 leg_counting     (N=200, static_mod_bias)
    3) LoRA r8 countdown        (N=100, resid_steer_all)

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/exp_b_dynamics_and_positions.py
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

BASE_MODEL = "outputs/sft_qwen3_4b"
LEG_RUN_DIR = "experiments/constant_nudge/results/leg_counting_clean/r8"
LEG_SAMPLES = "experiments/constant_nudge/results/geometry/pilot_leg_counting/eval/ckpt_step150.json"
LEG_VECS = "experiments/constant_nudge/results/geometry/pilot_leg_counting/static_vectors.pt"
ARITH_VECS = "experiments/constant_nudge/results/geometry/pilot_fullft_arith/static_vectors.pt"
PRIOR_VECS = "experiments/constant_nudge/results/geometry/pilot_static_cond/static_vectors.pt"
OUT = "experiments/constant_nudge/results/geometry/exp_b_dynamics_pos"

MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
L = 36
STEPS = [50, 100, 150, 200, 250]

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)


def cos_vec(a, b):
    na, nb = a.norm().item(), b.norm().item()
    return 0.0 if na < 1e-12 or nb < 1e-12 else float((a @ b).item() / (na * nb))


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


# ============================================================================
# Part B1: Training Dynamics on leg_counting_clean/r8 (steps 50..250)
# ============================================================================
def run_b1_dynamics():
    print("\n================ PART B1: leg_counting dynamics (steps 50..250) ================", flush=True)
    t0 = time.time()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(dev).eval()

    adapters = {st: load_lora_gpu(f"{LEG_RUN_DIR}/checkpoint-{st}", dev) for st in STEPS}

    # Precompute weight Frobenius norms & pairwise weight cosines (exact via trace: <B1A1, B2A2> = tr((B1^T B2)(A2 A1^T)))
    w_norms = {}
    for st in STEPS:
        sq = 0.0
        for k, (A, B) in adapters[st].items():
            # ||B A||_F^2 = tr((B^T B)(A A^T))
            sq += float(((B.T @ B) * (A @ A.T)).sum().item())
        w_norms[st] = sq ** 0.5

    def weight_cos(st1, st2):
        dot = 0.0
        for k in adapters[st1]:
            A1, B1 = adapters[st1][k]
            A2, B2 = adapters[st2][k]
            dot += float(((B1.T @ B2) * (A2 @ A1.T)).sum().item())
        return dot / (w_norms[st1] * w_norms[st2] + 1e-12)

    lin = {}
    for l, layer in enumerate(model.model.layers):
        for m in MODS:
            sub = layer
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub

    ds = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items = list(ds)
    rows = json.load(open(LEG_SAMPLES))["samples"][:32]
    seqs = []
    for r in rows:
        msgs = [{"role": "system", "content": elv.SYSTEM_PROMPT},
                {"role": "user", "content": items[r["idx"]]["question"]}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs.append((pi, ri))

    # --- A1: module-level R^2_const for all 5 checkpoints in a SINGLE forward pass ---
    mod_sum = {st: {} for st in STEPS}
    mod_sq = {st: defaultdict(float) for st in STEPS}
    cur = {"mask": None}
    handles = []
    for (l, m), sub in lin.items():
        def mk(l=l, m=m):
            def h(mod, inp, out):
                x = inp[0][0][cur["mask"]].float()
                for st in STEPS:
                    A, B = adapters[st][(l, m)]
                    z = (x @ A.T) @ B.T
                    s = z.sum(dim=0).double()
                    mod_sum[st][(l, m)] = s if (l, m) not in mod_sum[st] else mod_sum[st][(l, m)] + s
                    mod_sq[st][(l, m)] += float((z.double() ** 2).sum().item())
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

    mod_mean = {}
    mod_r2 = {}
    mod_mean_norm = {}
    for st in STEPS:
        mod_mean[st] = {k: (v / ntok).float().cpu() for k, v in mod_sum[st].items()}
        tot_e = sum(mod_sq[st].values())
        tot_s = sum(float((mod_sum[st][k] ** 2).sum().item()) / ntok for k in mod_sum[st])
        by_q = {}
        for q in range(4):
            ks = [(l, m) for l in range(q * 9, (q + 1) * 9) for m in MODS]
            e = sum(mod_sq[st][k] for k in ks)
            s = sum(float((mod_sum[st][k] ** 2).sum().item()) / ntok for k in ks)
            by_q[f"q{q}"] = round(s / max(e, 1e-12), 4)
        mod_r2[st] = {"overall": round(tot_s / max(tot_e, 1e-12), 4), "by_q": by_q}
        mod_mean_norm[st] = round(
            sum(v.norm().item() for v in mod_mean[st].values()) / len(mod_mean[st]), 5
        )

    # --- A2: exact per-block incremental residual delta per checkpoint (consistent with Pilots 1-4) ---
    base_inc = [None] * L
    cur_inc = [None] * L
    cur_hout = [None] * L
    r_handles = []
    for l, layer in enumerate(model.model.layers):
        def mk_r(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                cur_inc[l] = (h_out - h_in)[cur["mask"]].float().clone()
                cur_hout[l] = h_out[cur["mask"]].float().clone()
            return h
        r_handles.append(layer.register_forward_hook(mk_r()))

    active = {"ad": None}
    ad_handles = []
    for (l, m), sub in lin.items():
        def mk_a(l=l, m=m):
            def h(mod, inp, out):
                ad = active["ad"]
                if ad is None:
                    return out
                A, B = ad[(l, m)]
                return out + ((inp[0].float() @ A.T) @ B.T).to(out.dtype)
            return h
        ad_handles.append(sub.register_forward_hook(mk_a()))

    res_sum = {st: [None] * L for st in STEPS}
    res_sq = {st: [0.0] * L for st in STEPS}
    base_sq = [0.0] * L
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask

            active["ad"] = None
            model(input_ids=ids, use_cache=False)
            for l in range(L):
                base_inc[l] = cur_inc[l]
                base_sq[l] += float((cur_hout[l].double() ** 2).sum().item())

            for st in STEPS:
                active["ad"] = adapters[st]
                model(input_ids=ids, use_cache=False)
                for l in range(L):
                    d = (cur_inc[l] - base_inc[l]).double()
                    s = d.sum(dim=0)
                    res_sum[st][l] = s if res_sum[st][l] is None else res_sum[st][l] + s
                    res_sq[st][l] += float((d ** 2).sum().item())

    for h in r_handles + ad_handles:
        h.remove()

    base_rms = [round((base_sq[l] / (ntok * 2560)) ** 0.5, 5) for l in range(L)]
    with open(f"{OUT}/base_resid_rms.json", "w") as f:
        json.dump(base_rms, f, indent=2)
    print(f"  base_resid_rms: L0={base_rms[0]:.3f} L9={base_rms[9]:.3f} L18={base_rms[18]:.3f} L27={base_rms[27]:.3f} L35={base_rms[35]:.3f}", flush=True)

    resid_mean = {}
    resid_r2 = {}
    resid_norm = {}
    for st in STEPS:
        resid_mean[st] = {l: (res_sum[st][l] / ntok).float().cpu() for l in range(L)}
        tot_e = sum(res_sq[st])
        tot_s = sum(float((res_sum[st][l] ** 2).sum().item()) / ntok for l in range(L))
        by_q = {}
        for q in range(4):
            ls = range(q * 9, (q + 1) * 9)
            e = sum(res_sq[st][l] for l in ls)
            s = sum(float((res_sum[st][l] ** 2).sum().item()) / ntok for l in ls)
            by_q[f"q{q}"] = round(s / max(e, 1e-12), 4)
        resid_r2[st] = {"overall": round(tot_s / max(tot_e, 1e-12), 4), "by_q": by_q}
        resid_norm[st] = round(sum(resid_mean[st][l].norm().item() for l in range(L)) / L, 4)

    # Pairwise directional alignment against step150 and step250
    dynamics = {}
    for st in STEPS:
        r_cos_150 = [cos_vec(resid_mean[st][l], resid_mean[150][l]) for l in range(L)]
        r_cos_250 = [cos_vec(resid_mean[st][l], resid_mean[250][l]) for l in range(L)]
        m_cos_150 = [cos_vec(mod_mean[st][k], mod_mean[150][k]) for k in mod_mean[st]]
        m_cos_250 = [cos_vec(mod_mean[st][k], mod_mean[250][k]) for k in mod_mean[st]]
        dynamics[f"step{st}"] = {
            "w_fro_norm": round(w_norms[st], 4),
            "mod_r2": mod_r2[st],
            "resid_r2": resid_r2[st],
            "mean_mod_bias_norm": mod_mean_norm[st],
            "mean_resid_shift_norm": resid_norm[st],
            "cos_vs_step150": {
                "weight": round(weight_cos(st, 150), 4),
                "mod_bias": round(sum(m_cos_150) / len(m_cos_150), 4),
                "resid_shift": round(sum(r_cos_150) / L, 4),
                "resid_by_q": {f"q{q}": round(sum(r_cos_150[q * 9:(q + 1) * 9]) / 9, 4) for q in range(4)},
            },
            "cos_vs_step250": {
                "weight": round(weight_cos(st, 250), 4),
                "mod_bias": round(sum(m_cos_250) / len(m_cos_250), 4),
                "resid_shift": round(sum(r_cos_250) / L, 4),
                "resid_by_q": {f"q{q}": round(sum(r_cos_250[q * 9:(q + 1) * 9]) / 9, 4) for q in range(4)},
            },
        }
        d = dynamics[f"step{st}"]
        print(
            f"  step{st:3d} | ||dW||={d['w_fro_norm']:.3f}  modR2={d['mod_r2']['overall']:.3f}  "
            f"resR2={d['resid_r2']['overall']:.3f}  ||dh||={d['mean_resid_shift_norm']:.3f}  "
            f"cos150(w/mod/res)={d['cos_vs_step150']['weight']:.2f}/{d['cos_vs_step150']['mod_bias']:.2f}/{d['cos_vs_step150']['resid_shift']:.2f}  "
            f"cos250(res)={d['cos_vs_step250']['resid_shift']:.2f}",
            flush=True,
        )

    # Save step50 & step250 vectors for causal eval in vLLM
    dyn_vecs = {
        f"step{st}": {"mod_mean": mod_mean[st], "resid_mean": resid_mean[st]}
        for st in (50, 150, 250)
    }
    torch.save(dyn_vecs, f"{OUT}/leg_dynamics_vectors.pt")

    del model, adapters
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Part B1 extraction done in {time.time() - t0:.1f}s (ntok={ntok})", flush=True)
    return {"ntok": ntok, "steps": dynamics}, dyn_vecs


# ============================================================================
# Part B2: vLLM Positional Steering + Step-50/250 Causal Checks
# ============================================================================
def should_apply(mode, is_prefill, gen_step):
    if mode == "all":
        return True
    if mode == "prefill_only":
        return is_prefill
    if mode == "decode_only":
        return not is_prefill
    if mode == "first_16_gen":
        return (not is_prefill) and (gen_step <= 16)
    if mode == "first_32_gen":
        return (not is_prefill) and (gen_step <= 32)
    if mode == "first_64_gen":
        return (not is_prefill) and (gen_step <= 64)
    if mode == "after_32_gen":
        return (not is_prefill) and (gen_step > 32)
    raise ValueError(mode)


def install_positional_hooks(llm, kind, vectors, mode, state):
    """Install layer-0 step tracker + positional static steering hooks in vLLM."""
    def _setup(model):
        if hasattr(model, "_cn_handles"):
            for h in model._cn_handles:
                h.remove()
        model._cn_handles = []
        if kind is None:
            return

        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        # Layer-0 pre-hook tracks exact prefill vs 1-indexed decode step
        def pre_l0(mod, inp):
            positions = inp[0]
            ntok = int(positions.shape[0])
            # Prefill passes either contain pos==0 or more tokens than active batch size
            is_pre = (ntok > state["chunk_n"]) or bool((positions == 0).any().item())
            state["is_prefill"] = is_pre
            if not is_pre:
                state["gen_step"] += 1
            if state["debug_left"] > 0:
                print(
                    f"      [hook trace] chunk_n={state['chunk_n']} ntok={ntok} "
                    f"is_prefill={is_pre} gen_step={state['gen_step']} "
                    f"apply={should_apply(mode, is_pre, state['gen_step'])}",
                    flush=True,
                )
                state["debug_left"] -= 1

        model._cn_handles.append(model.model.layers[0].register_forward_pre_hook(pre_l0))

        if kind == "resid":
            vecs = {l: vectors[l].to(dev, dtype=dtype) for l in range(L)}
            for l, layer in enumerate(model.model.layers):
                v = vecs[l]
                def mk(v=v):
                    def h(mod, inp, out):
                        if not should_apply(mode, state["is_prefill"], state["gen_step"]):
                            return out
                        return (out[0] + v, out[1])
                    return h
                model._cn_handles.append(layer.register_forward_hook(mk()))

        elif kind == "mod_bias":
            vecs = {k: v.to(dev, dtype=dtype) for k, v in vectors.items()}
            for l, layer in enumerate(model.model.layers):
                qkv_b = torch.cat([
                    vecs[(l, "self_attn.q_proj")],
                    vecs[(l, "self_attn.k_proj")],
                    vecs[(l, "self_attn.v_proj")],
                ], dim=0)
                o_b = vecs[(l, "self_attn.o_proj")]
                gu_b = torch.cat([
                    vecs[(l, "mlp.gate_proj")],
                    vecs[(l, "mlp.up_proj")],
                ], dim=0)
                d_b = vecs[(l, "mlp.down_proj")]

                def add_bias(b):
                    def h(mod, inp, out):
                        if not should_apply(mode, state["is_prefill"], state["gen_step"]):
                            return out
                        if isinstance(out, tuple):
                            return (out[0] + b,) + out[1:]
                        return out + b
                    return h

                model._cn_handles.append(layer.self_attn.qkv_proj.register_forward_hook(add_bias(qkv_b)))
                model._cn_handles.append(layer.self_attn.o_proj.register_forward_hook(add_bias(o_b)))
                model._cn_handles.append(layer.mlp.gate_up_proj.register_forward_hook(add_bias(gu_b)))
                model._cn_handles.append(layer.mlp.down_proj.register_forward_hook(add_bias(d_b)))
        else:
            raise ValueError(kind)

    llm.apply_model(_setup)


def run_chunked_eval(llm, task, ds, items, prompts, max_tokens, kind, vectors, mode, chunk_size=32, debug_first=False):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=max_tokens, seed=9999)
    state = {"chunk_n": chunk_size, "is_prefill": True, "gen_step": 0, "debug_left": 6 if debug_first else 0}
    install_positional_hooks(llm, kind, vectors, mode, state)

    t0 = time.time()
    all_texts = []
    cutoffs = 0
    for start in range(0, len(prompts), chunk_size):
        chunk = prompts[start:start + chunk_size]
        state["chunk_n"] = len(chunk)
        state["is_prefill"] = True
        state["gen_step"] = 0
        outs = llm.generate(chunk, sp, use_tqdm=False)
        for o in outs:
            all_texts.append(o.outputs[0].text)
            if o.outputs[0].finish_reason == "length":
                cutoffs += 1

    elapsed = time.time() - t0
    res, _ = elv.score(task, ds, items, all_texts)
    res["mean_chars"] = round(sum(len(t) for t in all_texts) / len(all_texts), 1)
    res["cutoff_rate"] = round(cutoffs / len(all_texts), 4)
    res["elapsed_s"] = round(elapsed, 1)
    return res


def make_prompts(tok, task, n, task_params=None):
    ds = reasoning_gym.create_dataset(task, size=n, seed=9999, **(task_params or {}))
    items = list(ds)
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT},
             {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        for it in items
    ]
    return ds, items, prompts


def main():
    t_all = time.time()
    os.makedirs(OUT, exist_ok=True)
    summary = {}

    # 1. Part B1 dynamics extraction
    b1_extract, dyn_vecs = run_b1_dynamics()
    summary["b1_leg_dynamics_extract"] = b1_extract

    # 2. Load vLLM once on BASE_MODEL for all causal evals
    from vllm import LLM
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.75, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )

    # 2a. B1 causal check: leg_counting static_mod_bias & resid_steer at step 50, 150, 250 (N=200)
    print("\n================ PART B1b: leg_counting static steering at steps 50, 150, 250 (N=200) ================", flush=True)
    ds_leg, it_leg, pr_leg = make_prompts(tok, "leg_counting", 200)
    b1_causal = {}
    for st in (50, 150, 250):
        for kind, key in (("mod_bias", "mod_mean"), ("resid", "resid_mean")):
            name = f"step{st}_{kind}"
            r = run_chunked_eval(llm, "leg_counting", ds_leg, it_leg, pr_leg, 1024, kind, dyn_vecs[f"step{st}"][key], "all", chunk_size=32)
            b1_causal[name] = r
            print(f"  {name:20s} | acc={r['acc']:.3f}  strict={r['acc_strict']:.3f}  fmt={r['format_rate']:.2f}  cut={r['cutoff_rate']:.2f}  chars={r['mean_chars']:.0f}  ({r['elapsed_s']}s)", flush=True)
    summary["b1_leg_dynamics_causal"] = b1_causal

    # 2b. Part B2: Token-Position Ablations across 3 tasks!
    pos_modes = ["all", "prefill_only", "decode_only", "first_16_gen", "first_32_gen", "first_64_gen", "after_32_gen"]
    b2 = {}

    # Task 1: leg_counting (LoRA r8, static_mod_bias, N=200)
    print("\n================ PART B2a: Position ablation — leg_counting (LoRA r8, static_mod_bias, N=200) ================", flush=True)
    leg_mod = torch.load(LEG_VECS, map_location="cpu")["step150"]["mod_mean"]
    b2["leg_counting_mod_bias"] = {}
    for i, m in enumerate(pos_modes):
        r = run_chunked_eval(llm, "leg_counting", ds_leg, it_leg, pr_leg, 1024, "mod_bias", leg_mod, m, chunk_size=32, debug_first=(i == 0))
        b2["leg_counting_mod_bias"][m] = r
        print(f"  {m:16s} | acc={r['acc']:.3f}  strict={r['acc_strict']:.3f}  fmt={r['format_rate']:.2f}  cut={r['cutoff_rate']:.2f}  chars={r['mean_chars']:.0f}  ({r['elapsed_s']}s)", flush=True)

    # Task 2: basic_arithmetic (Full-FT, resid_steer_all, N=200)
    print("\n================ PART B2b: Position ablation — basic_arithmetic (Full-FT, resid_steer_all, N=200) ================", flush=True)
    ds_ar, it_ar, pr_ar = make_prompts(tok, "basic_arithmetic", 200)
    ar_res = torch.load(ARITH_VECS, map_location="cpu")["resid_mean"]
    b2["basic_arithmetic_fullft_resid"] = {}
    for i, m in enumerate(pos_modes):
        r = run_chunked_eval(llm, "basic_arithmetic", ds_ar, it_ar, pr_ar, 1024, "resid", ar_res, m, chunk_size=32, debug_first=(i == 0))
        b2["basic_arithmetic_fullft_resid"][m] = r
        print(f"  {m:16s} | acc={r['acc']:.3f}  strict={r['acc_strict']:.3f}  fmt={r['format_rate']:.2f}  cut={r['cutoff_rate']:.2f}  chars={r['mean_chars']:.0f}  ({r['elapsed_s']}s)", flush=True)

    # Task 3: countdown (LoRA r8, resid_steer_all, N=100)
    print("\n================ PART B2c: Position ablation — countdown (LoRA r8, resid_steer_all, N=100) ================", flush=True)
    ds_cnt, it_cnt, pr_cnt = make_prompts(
        tok, "countdown", 100,
        {"min_numbers": 4, "max_numbers": 5, "min_target": 10, "max_target": 200},
    )
    cnt_res = torch.load(PRIOR_VECS, map_location="cpu")["resid_mean"]["countdown_r8|countdown"]
    b2["countdown_r8_resid"] = {}
    for m in ["all", "prefill_only", "decode_only", "first_32_gen", "after_32_gen"]:
        r = run_chunked_eval(llm, "countdown", ds_cnt, it_cnt, pr_cnt, 2048, "resid", cnt_res, m, chunk_size=32)
        b2["countdown_r8_resid"][m] = r
        print(f"  {m:16s} | acc={r['acc']:.3f}  strict={r['acc_strict']:.3f}  fmt={r['format_rate']:.2f}  cut={r['cutoff_rate']:.2f}  chars={r['mean_chars']:.0f}  ({r['elapsed_s']}s)", flush=True)

    summary["b2_position_ablations"] = b2
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL DONE in {(time.time() - t_all)/60:.1f} min -> {OUT}/summary.json", flush=True)


if __name__ == "__main__":
    main()
