"""Zero-training pilot: Constant Style Prior vs. Input-Conditional Circuit in RLVR-LoRA.

Tests Direction #2 (+ #1/#3 hooks) directly on the 5 existing Qwen3-4B LoRA checkpoints:
  countdown_r8, countdown_r32, countdown_r4, syllogism_r8, shortest_path_r8.

Phase A (--phase extract):
  Teacher-forced forward passes on N cached eval samples (response tokens) to compute:
  1. Exact per-(layer, module) LoRA output mean z_bar[l, m] and R^2_const = ||E[z]||^2 / E[||z||^2]
     (fraction of LoRA output energy that is purely constant / input-independent).
  2. Exact per-block residual-update delta d[l](t) = (h_RL[l] - h_RL[l-1]) - (h_base[l] - h_base[l-1]),
     its mean d_bar[l], and its R^2_const.
  3. Cross-rank alignment: cosine(d_bar_r8, d_bar_r32) per layer (despite weight cos = 0.000!).
  4. Cross-input invariance: cosine(z_bar(adapter on own task), z_bar(adapter on other task)).
  Saves vectors + summary JSON to results/geometry/pilot_static_cond/.

Phase B (--phase eval):
  Causal generation evaluation (HF batched generate with KV cache, T=0.1, paper protocol) testing:
  - base:              untouched SFT base
  - full:              base + full LoRA adapter
  - static_mod_bias:   base + constant z_bar[l,m] on every LoRA linear (0% input dependence)
  - cond_only:         base + (LoRA(x) - z_bar[l,m]) (0% constant bias, pure input-conditional)
  - resid_steer_all:   base + 36 constant block residual-delta vectors d_bar[l]
  - resid_steer_q1:    base + only 9 constant residual vectors in middle blocks 9..17
  - cross-adapter / surgical variants (e.g., shortest_path minus q3 static bias).

Usage (from repo root, with .venv-vllm/bin/python):
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/pilot_static_vs_cond.py --phase extract
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/pilot_static_vs_cond.py --phase eval --num_samples 100
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from collections import defaultdict

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

R = "experiments/countdown_lora/results"
OUT = "experiments/constant_nudge/results/geometry/pilot_static_cond"
BASE_MODEL = "outputs/sft_qwen3_4b"

ADAPTERS = {
    "countdown_r8": f"{R}/sft_rank_sweep/r8",
    "countdown_r32": f"{R}/sft_r32/r32",
    "countdown_r4": f"{R}/sft_rank_sweep/r4",
    "syllogism_r8": f"{R}/other_tasks/syllogism/r8",
    "shortest_path_r8": f"{R}/other_tasks/shortest_path/r8",
}
OWN_TASK = {
    "countdown_r8": "countdown",
    "countdown_r32": "countdown",
    "countdown_r4": "countdown",
    "syllogism_r8": "syllogism",
    "shortest_path_r8": "shortest_path",
}
EVAL_CACHE = {
    "countdown": f"{R}/sft_rank_sweep/eval/r8_step300.json",
    "syllogism": f"{R}/other_tasks/syllogism/eval/r8_step300.json",
    "shortest_path": f"{R}/other_tasks/shortest_path/eval/r8_step300.json",
}
MODS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]
L = 36

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))


def load_elv():
    elv = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(elv)
    return elv


def load_adapters_gpu(dev):
    fac = defaultdict(dict)
    for an, p in ADAPTERS.items():
        cfg = json.load(open(f"{p}/adapter_config.json"))
        s = cfg["lora_alpha"] / cfg["r"]
        with safe_open(f"{p}/adapter_model.safetensors", "pt") as f:
            for l in range(L):
                for m in MODS:
                    st = f"base_model.model.model.layers.{l}.{m}"
                    A = f.get_tensor(st + ".lora_A.weight").float().to(dev)
                    B = f.get_tensor(st + ".lora_B.weight").float().to(dev) * s
                    fac[an][(l, m)] = (A, B)
    return fac


def get_linear_map(model):
    lin = {}
    for l, layer in enumerate(model.model.layers):
        for m in MODS:
            sub = layer
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub
    return lin


def load_cached_sequences(task, n, tok, max_resp, elv):
    import reasoning_gym
    ds = reasoning_gym.create_dataset(task, size=200, seed=9999, **elv.TASK_PARAMS.get(task, {}))
    items = list(ds)
    samples = json.load(open(EVAL_CACHE[task]))["samples"]
    seqs = []
    for s in samples[:n]:
        msgs = [
            {"role": "system", "content": elv.SYSTEM_PROMPT},
            {"role": "user", "content": items[s["idx"]]["question"]},
        ]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(s["response"], add_special_tokens=False)["input_ids"][:max_resp]
        if len(ri) > 0:
            seqs.append((pi, ri, s["correct"]))
    return seqs


def cos_vec(a, b):
    na = a.norm().item()
    nb = b.norm().item()
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float((a @ b).item() / (na * nb))


# =====================================================================
# PHASE A: Extract static vectors & variance decomposition
# =====================================================================
def run_extract(args):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda"
    elv = load_elv()
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(dev).eval()
    fac = load_adapters_gpu(dev)

    # Add one norm-matched random rank-8 control for R^2_const baseline
    gen = torch.Generator(device=dev).manual_seed(0)
    for key, (A, B) in fac["countdown_r8"].items():
        Ar = torch.randn(A.shape, generator=gen, device=dev)
        Br = torch.randn(B.shape, generator=gen, device=dev)
        Br *= torch.linalg.norm(B @ A) / torch.linalg.norm(Br @ Ar)
        fac["random_r8"][key] = (Ar, Br)

    all_names = list(fac.keys())
    lin = get_linear_map(model)

    tasks = ["countdown", "syllogism", "shortest_path"]
    seqs_by_task = {t: load_cached_sequences(t, args.n_extract, tok, args.max_resp_tokens, elv) for t in tasks}

    # --- Part A1: Module-level LoRA output decomposition (z_bar and R^2_const) ---
    # Evaluated on base hidden states across all 3 tasks (lets us test cross-input invariance too!)
    mod_sum = defaultdict(lambda: defaultdict(lambda: None))
    mod_sq = defaultdict(lambda: defaultdict(float))
    mod_cnt = defaultdict(int)
    cur = {"task": None, "mask": None}

    handles = []
    for (l, m), sub in lin.items():
        def make_h(l=l, m=m):
            def hook(mod, inp, out):
                x = inp[0][0][cur["mask"]].float()  # [T, in]
                t = cur["task"]
                for an in all_names:
                    A, B = fac[an][(l, m)]
                    z = (x @ A.T) @ B.T  # [T, out]
                    s = z.sum(dim=0).double()
                    if mod_sum[(an, t)][(l, m)] is None:
                        mod_sum[(an, t)][(l, m)] = s
                    else:
                        mod_sum[(an, t)][(l, m)] += s
                    mod_sq[(an, t)][(l, m)] += z.pow(2).sum().item()
            return hook
        handles.append(sub.register_forward_hook(make_h()))

    for t in tasks:
        cur["task"] = t
        for pi, ri, _ in seqs_by_task[t]:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(ids.shape[1], dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            with torch.no_grad():
                model(ids)
            mod_cnt[t] += int(mask.sum())
        print(f"[A1] {t}: {mod_cnt[t]} response tokens done ({time.time()-t0:.1f}s)", flush=True)

    for h in handles:
        h.remove()

    # Compute module means and R^2_const
    mod_mean = {}
    mod_r2 = {}
    for an in all_names:
        for t in tasks:
            N = mod_cnt[t]
            r2_by_mod = defaultdict(list)
            r2_by_q = defaultdict(list)
            total_mean_sq = 0.0
            total_sq = 0.0
            for l in range(L):
                for m in MODS:
                    mu = (mod_sum[(an, t)][(l, m)] / N).float()
                    mod_mean[(an, t, l, m)] = mu
                    msq = mu.pow(2).sum().item()
                    esq = mod_sq[(an, t)][(l, m)] / N
                    r2 = msq / max(esq, 1e-12)
                    r2_by_mod[m].append(r2)
                    r2_by_q[l // 9].append(r2)
                    total_mean_sq += msq
                    total_sq += esq
            mod_r2[f"{an}|{t}"] = {
                "overall_energy_r2": total_mean_sq / max(total_sq, 1e-12),
                "by_mod": {m: sum(v) / len(v) for m, v in r2_by_mod.items()},
                "by_quartile": {f"q{q}": sum(v) / len(v) for q, v in r2_by_q.items()},
            }

    # --- Part A2: Exact block residual-stream delta d[l](t) = inc_RL[l] - inc_base[l] ---
    # Here we actually run the adapter forward so nonlinearities through q/k/v/gate/up are captured!
    active = {"an": None}
    lora_handles = []
    for (l, m), sub in lin.items():
        def make_add(l=l, m=m):
            def hook(mod, inp, out):
                an = active["an"]
                if an is None:
                    return out
                A, B = fac[an][(l, m)]
                return out + ((inp[0].float() @ A.T) @ B.T).to(out.dtype)
            return hook
        lora_handles.append(sub.register_forward_hook(make_add()))

    # Capture each block's residual increment: out - in
    block_inc = {}
    block_handles = []
    for l, layer in enumerate(model.model.layers):
        def make_bh(l=l):
            def hook(mod, inp, out):
                h_in = inp[0][0]  # [seq, d]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                block_inc[l] = (h_out - h_in)[cur["mask"]].float()  # [T, d]
            return hook
        block_handles.append(layer.register_forward_hook(make_bh()))

    resid_mean = {}   # (an, t) -> [L, d]
    resid_r2 = {}     # f"{an}|{t}" -> stats
    # Evaluate each real adapter on its own task (+ countdown_r8 on syllogism/shortest_path for cross-input)
    pairs_a2 = [
        ("countdown_r8", "countdown"),
        ("countdown_r32", "countdown"),
        ("countdown_r4", "countdown"),
        ("syllogism_r8", "syllogism"),
        ("shortest_path_r8", "shortest_path"),
        ("countdown_r8", "syllogism"),
        ("countdown_r8", "shortest_path"),
        ("random_r8", "countdown"),
    ]
    # Cache base block increments per task & sequence to avoid redundant base forwards
    for t in tasks:
        sub_pairs = [(an, tt) for (an, tt) in pairs_a2 if tt == t]
        d_sum = {an: [torch.zeros(model.config.hidden_size, device=dev, dtype=torch.float64) for _ in range(L)]
                 for an, _ in sub_pairs}
        d_sq = {an: [0.0 for _ in range(L)] for an, _ in sub_pairs}
        b_sq = [0.0 for _ in range(L)]
        ntok = 0
        for pi, ri, _ in seqs_by_task[t]:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(ids.shape[1], dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            with torch.no_grad():
                active["an"] = None
                model(ids)
                base_inc = {l: block_inc[l].clone() for l in range(L)}
                for l in range(L):
                    b_sq[l] += base_inc[l].pow(2).sum().item()
                for an, _ in sub_pairs:
                    active["an"] = an
                    model(ids)
                    for l in range(L):
                        delta = block_inc[l] - base_inc[l]
                        d_sum[an][l] += delta.sum(dim=0).double()
                        d_sq[an][l] += delta.pow(2).sum().item()
                active["an"] = None
            ntok += int(mask.sum())
        for an, _ in sub_pairs:
            mu_mat = torch.stack([(d_sum[an][l] / ntok).float() for l in range(L)], dim=0)  # [L, d]
            resid_mean[(an, t)] = mu_mat.cpu()
            r2_l = []
            rel_norm_l = []
            tot_m, tot_e = 0.0, 0.0
            for l in range(L):
                msq = mu_mat[l].pow(2).sum().item()
                esq = d_sq[an][l] / ntok
                bsq = b_sq[l] / ntok
                r2_l.append(msq / max(esq, 1e-12))
                rel_norm_l.append((esq / max(bsq, 1e-12)) ** 0.5)
                tot_m += msq
                tot_e += esq
            resid_r2[f"{an}|{t}"] = {
                "overall_energy_r2": tot_m / max(tot_e, 1e-12),
                "by_layer_r2": [round(x, 4) for x in r2_l],
                "by_quartile_r2": {f"q{q}": round(sum(r2_l[9*q:9*(q+1)]) / 9, 4) for q in range(4)},
                "by_quartile_rel_delta": {f"q{q}": round(sum(rel_norm_l[9*q:9*(q+1)]) / 9, 4) for q in range(4)},
            }
        print(f"[A2] {t} exact block deltas done ({ntok} tokens, {time.time()-t0:.1f}s)", flush=True)

    for h in lora_handles + block_handles:
        h.remove()

    # --- Part A3: Cross-rank, cross-task, and cross-input cosine alignment ---
    def layer_cosines(A_mat, B_mat):
        cs = [cos_vec(A_mat[l], B_mat[l]) for l in range(L)]
        return {
            "mean": round(sum(cs) / L, 4),
            "by_quartile": {f"q{q}": round(sum(cs[9*q:9*(q+1)]) / 9, 4) for q in range(4)},
            "by_layer": [round(x, 3) for x in cs],
        }

    alignments = {
        "r8_vs_r32_countdown_resid": layer_cosines(resid_mean[("countdown_r8", "countdown")],
                                                   resid_mean[("countdown_r32", "countdown")]),
        "r8_vs_r4_countdown_resid": layer_cosines(resid_mean[("countdown_r8", "countdown")],
                                                  resid_mean[("countdown_r4", "countdown")]),
        "r32_vs_r4_countdown_resid": layer_cosines(resid_mean[("countdown_r32", "countdown")],
                                                   resid_mean[("countdown_r4", "countdown")]),
        "r8_vs_random_countdown_resid": layer_cosines(resid_mean[("countdown_r8", "countdown")],
                                                      resid_mean[("random_r8", "countdown")]),
        "countdown_vs_syllogism_resid": layer_cosines(resid_mean[("countdown_r8", "countdown")],
                                                      resid_mean[("syllogism_r8", "syllogism")]),
        "countdown_vs_shortest_path_resid": layer_cosines(resid_mean[("countdown_r8", "countdown")],
                                                          resid_mean[("shortest_path_r8", "shortest_path")]),
        "syllogism_vs_shortest_path_resid": layer_cosines(resid_mean[("syllogism_r8", "syllogism")],
                                                          resid_mean[("shortest_path_r8", "shortest_path")]),
        "cnt_r8_on_cnt_vs_syl_inputs": layer_cosines(resid_mean[("countdown_r8", "countdown")],
                                                     resid_mean[("countdown_r8", "syllogism")]),
        "cnt_r8_on_cnt_vs_sp_inputs": layer_cosines(resid_mean[("countdown_r8", "countdown")],
                                                    resid_mean[("countdown_r8", "shortest_path")]),
    }

    # Also module-level cross-input invariance for countdown_r8 (z_bar on own task vs other tasks)
    mod_invar = {}
    for an in ["countdown_r8", "syllogism_r8", "shortest_path_r8"]:
        own = OWN_TASK[an]
        for other in tasks:
            if other == own:
                continue
            cs = [cos_vec(mod_mean[(an, own, l, m)], mod_mean[(an, other, l, m)]) for l in range(L) for m in MODS]
            mod_invar[f"{an}:{own}_vs_{other}"] = round(sum(cs) / len(cs), 4)

    # Save static vectors for Phase B
    save_vecs = {
        "resid_mean": {f"{an}|{t}": v for (an, t), v in resid_mean.items()},
        "mod_mean": {
            an: {(l, m): mod_mean[(an, OWN_TASK[an], l, m)].cpu() for l in range(L) for m in MODS}
            for an in ADAPTERS
        },
    }
    torch.save(save_vecs, f"{OUT}/static_vectors.pt")

    summary = {
        "n_extract": args.n_extract,
        "max_resp_tokens": args.max_resp_tokens,
        "mod_r2": mod_r2,
        "resid_r2": resid_r2,
        "alignments": alignments,
        "mod_cross_input_cos": mod_invar,
    }
    with open(f"{OUT}/extract_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ PHASE A SUMMARY ================")
    print("\n1) Constant-bias R^2 (fraction of energy explained by a single constant vector):")
    print(f"  {'adapter|task':30s} | {'mod R^2':>8s} | {'resid R^2':>9s} | resid R^2 by quartile (q0/q1/q2/q3)")
    for k, v in resid_r2.items():
        mr2 = mod_r2[k]["overall_energy_r2"]
        q = v["by_quartile_r2"]
        print(f"  {k:30s} | {mr2:8.3f} | {v['overall_energy_r2']:9.3f} | "
              f"{q['q0']:.2f} / {q['q1']:.2f} / {q['q2']:.2f} / {q['q3']:.2f}")

    print("\n2) Cross-rank, cross-task, & cross-input cosine of static residual shift d_bar[l]:")
    for k, v in alignments.items():
        q = v["by_quartile"]
        print(f"  {k:35s} | mean={v['mean']:+.3f} | q0={q['q0']:+.2f} q1={q['q1']:+.2f} q2={q['q2']:+.2f} q3={q['q3']:+.2f}")

    print("\n3) Module-level cross-input cosine (same adapter on different task inputs):")
    for k, v in mod_invar.items():
        print(f"  {k:40s} | mean cos = {v:+.4f}")

    print(f"\nSaved {OUT}/extract_summary.json and static_vectors.pt in {time.time()-t0:.1f}s")


# =====================================================================
# PHASE B: Causal generation evaluation
# =====================================================================
def run_eval(args):
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    t0 = time.time()
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    elv = load_elv()
    import reasoning_gym
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    vecs = torch.load(f"{OUT}/static_vectors.pt", map_location="cpu", weights_only=False)

    # Pre-pack concatenated bias tensors per (adapter, layer) matching vLLM's fused QKV & gate_up
    packed_bias = {}
    for an, bm in vecs["mod_mean"].items():
        packed_bias[an] = {}
        for l in range(L):
            packed_bias[an][l] = {
                "qkv": torch.cat([bm[(l, "self_attn.q_proj")],
                                  bm[(l, "self_attn.k_proj")],
                                  bm[(l, "self_attn.v_proj")]], dim=0),
                "o": bm[(l, "self_attn.o_proj")],
                "gate_up": torch.cat([bm[(l, "mlp.gate_proj")],
                                      bm[(l, "mlp.up_proj")]], dim=0),
                "down": bm[(l, "mlp.down_proj")],
            }

    llm = LLM(
        model=args.base,
        dtype="bfloat16",
        max_model_len=512 + args.max_new_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_lora=True,
        max_lora_rank=32,
        max_loras=1,
        seed=9999,
    )

    hook_holder = {"handles": []}

    def clear_hooks(m):
        for h in hook_holder["handles"]:
            h.remove()
        hook_holder["handles"] = []

    def install_hooks(c):
        llm.apply_model(clear_hooks)
        mode = c["mode"]
        layers = c.get("layers", None)
        scale = c.get("scale", 1.0)
        if mode in ("base", "full"):
            return

        def reg(m):
            dev = next(m.parameters()).device
            dt = next(m.parameters()).dtype
            if mode in ("static_mod_bias", "cond_only", "full_minus_q3_bias"):
                sign = 1.0 if mode == "static_mod_bias" else -1.0
                target_layers = set(range(27, 36)) if mode == "full_minus_q3_bias" else layers
                pb = packed_bias[c["bias_src"]]
                for l, layer in enumerate(m.model.layers):
                    if target_layers is not None and l not in target_layers:
                        continue
                    for mod, b_cpu in [
                        (layer.self_attn.qkv_proj, pb[l]["qkv"]),
                        (layer.self_attn.o_proj, pb[l]["o"]),
                        (layer.mlp.gate_up_proj, pb[l]["gate_up"]),
                        (layer.mlp.down_proj, pb[l]["down"]),
                    ]:
                        b = (sign * scale * b_cpu).to(device=dev, dtype=dt)
                        def mk_lin(b=b):
                            def h(mod, inp, out):
                                if isinstance(out, tuple):
                                    return (out[0] + b,) + out[1:]
                                return out + b
                            return h
                        hook_holder["handles"].append(mod.register_forward_hook(mk_lin()))
            elif mode == "resid_steer":
                rm = vecs["resid_mean"][c["resid_key"]]
                for l, layer in enumerate(m.model.layers):
                    if layers is not None and l not in layers:
                        continue
                    v = (scale * rm[l]).to(device=dev, dtype=dt)
                    def mk_blk(v=v):
                        def h(mod, inp, out):
                            # Qwen3DecoderLayer returns (hidden_states, residual);
                            # actual post-block stream is hidden_states + residual.
                            return (out[0] + v, out[1])
                        return h
                    hook_holder["handles"].append(layer.register_forward_hook(mk_blk()))

        llm.apply_model(reg)

    EXPERIMENTS = {
        "countdown": [
            ("base",               dict(mode="base")),
            ("full_r8",            dict(mode="full", adapter="countdown_r8")),
            ("static_mod_bias",    dict(mode="static_mod_bias", bias_src="countdown_r8", layers=None, scale=1.0)),
            ("cond_only",          dict(mode="cond_only", adapter="countdown_r8", bias_src="countdown_r8", layers=None, scale=1.0)),
            ("resid_steer_all",    dict(mode="resid_steer", resid_key="countdown_r8|countdown", layers=None, scale=1.0)),
            ("resid_steer_q1",     dict(mode="resid_steer", resid_key="countdown_r8|countdown", layers=set(range(9, 18)), scale=1.0)),
            ("static_mod_q1",      dict(mode="static_mod_bias", bias_src="countdown_r8", layers=set(range(9, 18)), scale=1.0)),
            ("cross_r32_static",   dict(mode="static_mod_bias", bias_src="countdown_r32", layers=None, scale=1.0)),
        ],
        "syllogism": [
            ("base",               dict(mode="base")),
            ("full_r8",            dict(mode="full", adapter="syllogism_r8")),
            ("static_mod_bias",    dict(mode="static_mod_bias", bias_src="syllogism_r8", layers=None, scale=1.0)),
            ("cond_only",          dict(mode="cond_only", adapter="syllogism_r8", bias_src="syllogism_r8", layers=None, scale=1.0)),
            ("resid_steer_all",    dict(mode="resid_steer", resid_key="syllogism_r8|syllogism", layers=None, scale=1.0)),
            ("cross_cnt_static",   dict(mode="static_mod_bias", bias_src="countdown_r8", layers=None, scale=1.0)),
        ],
        "shortest_path": [
            ("base",               dict(mode="base")),
            ("full_r8",            dict(mode="full", adapter="shortest_path_r8")),
            ("static_mod_bias",    dict(mode="static_mod_bias", bias_src="shortest_path_r8", layers=None, scale=1.0)),
            ("cond_only",          dict(mode="cond_only", adapter="shortest_path_r8", bias_src="shortest_path_r8", layers=None, scale=1.0)),
            ("full_minus_q3_bias", dict(mode="full_minus_q3_bias", adapter="shortest_path_r8", bias_src="shortest_path_r8")),
            ("resid_steer_q1q2",   dict(mode="resid_steer", resid_key="shortest_path_r8|shortest_path", layers=set(range(9, 27)), scale=1.0)),
        ],
    }

    lora_id_map = {an: idx + 1 for idx, an in enumerate(ADAPTERS.keys())}
    all_results = {}
    for task in args.tasks:
        ds = reasoning_gym.create_dataset(task, size=args.num_samples, seed=9999, **elv.TASK_PARAMS.get(task, {}))
        items = list(ds)
        prompts = [
            [{"role": "system", "content": elv.SYSTEM_PROMPT},
             {"role": "user", "content": item["question"]}]
            for item in items
        ]
        sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_new_tokens, seed=9999)
        print(f"\n=== TASK: {task} (N={args.num_samples}, max_new_tokens={args.max_new_tokens}) ===", flush=True)
        task_res = {}
        for name, c in EXPERIMENTS[task]:
            cache_path = f"{OUT}/eval/{task}__{name}.json"
            if os.path.exists(cache_path) and not args.overwrite:
                m = json.load(open(cache_path))["metrics"]
                task_res[name] = m
                print(f"  [cached] {name:20s} | acc={m['acc']:.3f}  strict={m['acc_strict']:.3f}  fmt={m['format_rate']:.2f}  chars={m['mean_chars']:.0f}", flush=True)
                continue
            ts = time.time()
            install_hooks(c)
            ad_name = c.get("adapter")
            lora_req = LoRARequest(ad_name, lora_id_map[ad_name], ADAPTERS[ad_name]) if ad_name else None
            outs = llm.chat(prompts, sampling, lora_request=lora_req, use_tqdm=False)
            resps = [o.outputs[0].text for o in outs]
            metrics, rows = elv.score(task, ds, items, resps)
            metrics["mean_chars"] = sum(len(r["response"]) for r in rows) / len(rows)
            metrics["cutoff_rate"] = sum("</think>" not in r["response"] for r in rows) / len(rows)
            metrics["elapsed_s"] = round(time.time() - ts, 1)
            with open(cache_path, "w") as f:
                json.dump({"metrics": metrics, "samples": rows}, f, indent=1)
            task_res[name] = metrics
            print(f"  {name:20s} | acc={metrics['acc']:.3f}  strict={metrics['acc_strict']:.3f}  "
                  f"fmt={metrics['format_rate']:.2f}  cut={metrics['cutoff_rate']:.2f}  "
                  f"chars={metrics['mean_chars']:.0f}  ({metrics['elapsed_s']:.0f}s)", flush=True)
        all_results[task] = task_res

    llm.apply_model(clear_hooks)
    with open(f"{OUT}/eval_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDone all evals in {(time.time()-t0)/60:.1f} min -> {OUT}/eval_summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["extract", "eval", "both"])
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--n_extract", type=int, default=32)
    ap.add_argument("--max_resp_tokens", type=int, default=768)
    ap.add_argument("--tasks", nargs="+", default=["countdown", "syllogism", "shortest_path"])
    ap.add_argument("--num_samples", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.phase in ("extract", "both"):
        run_extract(args)
    if args.phase in ("eval", "both"):
        run_eval(args)


if __name__ == "__main__":
    main()
