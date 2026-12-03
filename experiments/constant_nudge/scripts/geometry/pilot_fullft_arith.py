"""Constant Nudge (Static Bias vs. Input-Conditional) test on FULL-PARAMETER GRPO (basic_arithmetic).

Evaluates /mnt/vol/rlvr/curriculum/arith_Anolp_seed1 (pulled to outputs/fullft_arith_nolp),
trained with full-parameter GRPO (lr=5e-6, dapo, beta=0, length_penalty=False, 300 steps)
from outputs/sft_qwen3_4b.

Step 1: Score base & full_ft on basic_arithmetic (N=200, seed=9999, T=0.1, vLLM).
Step 2: Exact full-FT extraction on N=48 responses:
        - Module-level static bias z_bar[l,m] = E[(W_rl - W_base) x] & mod R^2_const
        - Exact block residual delta d_bar[l] = E[(h_RL[l]-h_RL[l-1]) - (h_base[l]-h_base[l-1])] & resid R^2_const
        - Norm-matched random full-rank perturbation control (per matrix ||ΔW||_F matched)
        - Cross-task cosine vs LoRA countdown / leg_counting / syllogism / shortest_path static shifts
Step 3: Causal generation evals (N=200, vLLM in-process hooks):
        On base:    base, rand_resid_steer, resid_steer_all, resid_steer_0.5, resid_steer_1.5,
                    resid_steer_q1, static_mod_bias, cross_cnt_resid_steer, cross_leg_resid_steer
        On full_ft: full_ft, full_minus_resid_mean, cond_only

Usage (repo root):
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/pilot_fullft_arith.py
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
import torch.nn.functional as F
import reasoning_gym
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

BASE_MODEL = "outputs/sft_qwen3_4b"
FULLFT_MODEL = "outputs/fullft_arith_nolp"
OUT = "experiments/constant_nudge/results/geometry/pilot_fullft_arith"
PRIOR_VECS = "experiments/constant_nudge/results/geometry/pilot_static_cond/static_vectors.pt"
LEG_VECS = "experiments/constant_nudge/results/geometry/pilot_leg_counting/static_vectors.pt"

MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
L = 36

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)


def cos_vec(a, b):
    na, nb = a.norm().item(), b.norm().item()
    return 0.0 if na < 1e-12 or nb < 1e-12 else float((a @ b).item() / (na * nb))


def get_lin_map(model):
    lin = {}
    for l, layer in enumerate(model.model.layers):
        for m in MODS:
            sub = layer
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub
    return lin


def extract_fullft(samples_json, n_extract=48, max_resp=512):
    t0 = time.time()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    ds = reasoning_gym.create_dataset("basic_arithmetic", size=200, seed=9999)
    items = list(ds)
    rows = json.load(open(samples_json))["samples"][:n_extract]
    seqs = []
    for r in rows:
        msgs = [{"role": "system", "content": elv.SYSTEM_PROMPT},
                {"role": "user", "content": items[r["idx"]]["question"]}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:max_resp]
        if ri:
            seqs.append((pi, ri))

    # Load both bf16 models on GPU (~16 GB total on 24GB 3090 Ti)
    m_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    m_rl = AutoModelForCausalLM.from_pretrained(FULLFT_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    lin_base = get_lin_map(m_base)
    lin_rl = get_lin_map(m_rl)

    # Measure weight-delta norms ||ΔW||_F / ||W||_F
    rel_norms = defaultdict(list)
    total_dw_sq = 0.0
    for (l, m), sb in lin_base.items():
        dw = (lin_rl[(l, m)].weight.data - sb.weight.data).float()
        dn = dw.norm().item()
        wn = sb.weight.data.float().norm().item()
        rel_norms[m].append(dn / max(wn, 1e-12))
        total_dw_sq += dn ** 2
    print(f"[extract] Full-FT ||tau||_F (252 linears) = {total_dw_sq**0.5:.4f}, "
          f"mean ||tau||/||W|| = {100*sum(sum(v)/len(v) for v in rel_norms.values())/len(rel_norms):.4f}%", flush=True)

    # Hooks for exact block residual increments & module linear deltas (W_rl - W_base) x_base
    cur = {"mask": None}
    base_inc = {}
    rl_inc = {}
    mod_sum = {}
    mod_sq = defaultdict(float)

    handles = []
    for l, layer in enumerate(m_base.model.layers):
        def mk_b(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                base_inc[l] = (h_out - h_in)[cur["mask"]].float()
            return h
        handles.append(layer.register_forward_hook(mk_b()))
    for l, layer in enumerate(m_rl.model.layers):
        def mk_r(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                rl_inc[l] = (h_out - h_in)[cur["mask"]].float()
            return h
        handles.append(layer.register_forward_hook(mk_r()))
    for (l, m), sb in lin_base.items():
        sr = lin_rl[(l, m)]
        def mk_m(l=l, m=m, sb=sb, sr=sr):
            def h(mod, inp, out):
                x = inp[0][0][cur["mask"]].float()
                dw = (sr.weight.data - sb.weight.data).float()
                z = F.linear(x, dw)
                s = z.sum(dim=0).double()
                mod_sum[(l, m)] = s if (l, m) not in mod_sum else mod_sum[(l, m)] + s
                mod_sq[(l, m)] += z.pow(2).sum().item()
            return h
        handles.append(sb.register_forward_hook(mk_m()))

    d_sum = [torch.zeros(m_base.config.hidden_size, device=dev, dtype=torch.float64) for _ in range(L)]
    d_sq = [0.0 for _ in range(L)]
    ntok = 0
    for pi, ri in seqs:
        ids = torch.tensor([pi + ri], device=dev)
        mask = torch.zeros(ids.shape[1], dtype=torch.bool, device=dev)
        mask[len(pi):] = True
        cur["mask"] = mask
        with torch.no_grad():
            m_base(ids)
            m_rl(ids)
            for l in range(L):
                delta = rl_inc[l] - base_inc[l]
                d_sum[l] += delta.sum(dim=0).double()
                d_sq[l] += delta.pow(2).sum().item()
        ntok += int(mask.sum())

    for h in handles:
        h.remove()

    # Compute learned mod_mean, mod_r2, resid_mean, resid_r2
    mod_mean = {}
    tot_mm, tot_me = 0.0, 0.0
    mod_r2_q = defaultdict(list)
    for l in range(L):
        for m in MODS:
            mu = (mod_sum[(l, m)] / ntok).float()
            mod_mean[(l, m)] = mu.cpu()
            msq = mu.pow(2).sum().item()
            esq = mod_sq[(l, m)] / ntok
            mod_r2_q[l // 9].append(msq / max(esq, 1e-12))
            tot_mm += msq
            tot_me += esq
    mod_r2_learned = {
        "overall": round(tot_mm / max(tot_me, 1e-12), 4),
        "by_q": {f"q{q}": round(sum(v) / len(v), 4) for q, v in mod_r2_q.items()},
    }

    resid_mean = torch.stack([(d_sum[l] / ntok).float() for l in range(L)], dim=0).cpu()
    r2_l = []
    tot_rm, tot_re = 0.0, 0.0
    for l in range(L):
        msq = resid_mean[l].pow(2).sum().item()
        esq = d_sq[l] / ntok
        r2_l.append(msq / max(esq, 1e-12))
        tot_rm += msq
        tot_re += esq
    resid_r2_learned = {
        "overall": round(tot_rm / max(tot_re, 1e-12), 4),
        "by_q": {f"q{q}": round(sum(r2_l[9*q:9*(q+1)]) / 9, 4) for q in range(4)},
    }

    # Norm-matched random full-rank control: replace m_rl weights in-place with W_base + rand(norm=||ΔW||)
    gen = torch.Generator(device=dev).manual_seed(0)
    with torch.no_grad():
        for (l, m), sb in lin_base.items():
            sr = lin_rl[(l, m)]
            dn = (sr.weight.data - sb.weight.data).float().norm().item()
            r_dw = torch.randn(sb.weight.shape, generator=gen, device=dev, dtype=torch.float32)
            r_dw *= dn / r_dw.norm().clamp_min(1e-12)
            sr.weight.data.copy_((sb.weight.data.float() + r_dw).to(torch.bfloat16))

    # Re-run exact block + module stats for random full-rank control
    rmod_sum = {}
    rmod_sq = defaultdict(float)
    rd_sum = [torch.zeros(m_base.config.hidden_size, device=dev, dtype=torch.float64) for _ in range(L)]
    rd_sq = [0.0 for _ in range(L)]
    handles = []
    for l, layer in enumerate(m_base.model.layers):
        def mk_b(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]; h_out = (out[0] if isinstance(out, tuple) else out)[0]
                base_inc[l] = (h_out - h_in)[cur["mask"]].float()
            return h
        handles.append(layer.register_forward_hook(mk_b()))
    for l, layer in enumerate(m_rl.model.layers):
        def mk_r(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]; h_out = (out[0] if isinstance(out, tuple) else out)[0]
                rl_inc[l] = (h_out - h_in)[cur["mask"]].float()
            return h
        handles.append(layer.register_forward_hook(mk_r()))
    for (l, m), sb in lin_base.items():
        sr = lin_rl[(l, m)]
        def mk_m(l=l, m=m, sb=sb, sr=sr):
            def h(mod, inp, out):
                x = inp[0][0][cur["mask"]].float()
                dw = (sr.weight.data - sb.weight.data).float()
                z = F.linear(x, dw)
                s = z.sum(dim=0).double()
                rmod_sum[(l, m)] = s if (l, m) not in rmod_sum else rmod_sum[(l, m)] + s
                rmod_sq[(l, m)] += z.pow(2).sum().item()
            return h
        handles.append(sb.register_forward_hook(mk_m()))

    for pi, ri in seqs:
        ids = torch.tensor([pi + ri], device=dev)
        mask = torch.zeros(ids.shape[1], dtype=torch.bool, device=dev)
        mask[len(pi):] = True
        cur["mask"] = mask
        with torch.no_grad():
            m_base(ids)
            m_rl(ids)
            for l in range(L):
                delta = rl_inc[l] - base_inc[l]
                rd_sum[l] += delta.sum(dim=0).double()
                rd_sq[l] += delta.pow(2).sum().item()
    for h in handles:
        h.remove()

    rt_mm = sum((rmod_sum[(l, m)] / ntok).float().pow(2).sum().item() for l in range(L) for m in MODS)
    rt_me = sum(rmod_sq[(l, m)] / ntok for l in range(L) for m in MODS)
    rt_rm = sum((rd_sum[l] / ntok).float().pow(2).sum().item() for l in range(L))
    rt_re = sum(rd_sq[l] / ntok for l in range(L))
    mod_r2_rand = round(rt_mm / max(rt_me, 1e-12), 4)
    resid_r2_rand = round(rt_rm / max(rt_re, 1e-12), 4)

    # Cross-task residual cosine against LoRA adapters
    cross_cos = {}
    if os.path.exists(PRIOR_VECS):
        pv = torch.load(PRIOR_VECS, map_location="cpu", weights_only=False)["resid_mean"]
        for k in ("countdown_r8|countdown", "syllogism_r8|syllogism", "shortest_path_r8|shortest_path"):
            if k in pv:
                cs = [cos_vec(resid_mean[l], pv[k][l]) for l in range(L)]
                cross_cos[k] = {"mean": round(sum(cs) / L, 4),
                                "by_q": {f"q{q}": round(sum(cs[9*q:9*(q+1)]) / 9, 4) for q in range(4)}}
    if os.path.exists(LEG_VECS):
        lv = torch.load(LEG_VECS, map_location="cpu", weights_only=False)
        lk = next(iter(lv))
        cs = [cos_vec(resid_mean[l], lv[lk]["resid_mean"][l]) for l in range(L)]
        cross_cos["leg_counting_r8"] = {"mean": round(sum(cs) / L, 4),
                                        "by_q": {f"q{q}": round(sum(cs[9*q:9*(q+1)]) / 9, 4) for q in range(4)}}

    del m_base, m_rl, lin_base, lin_rl
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[extract full-FT] {ntok} tokens in {time.time()-t0:.1f}s | "
          f"mod R^2={mod_r2_learned['overall']} (rand {mod_r2_rand}) | "
          f"resid R^2={resid_r2_learned['overall']} (rand {resid_r2_rand})", flush=True)
    return {
        "ntok": ntok,
        "tau_fro_norm": round(total_dw_sq ** 0.5, 4),
        "mod_r2": {"learned": mod_r2_learned, "random": mod_r2_rand},
        "resid_r2": {"learned": resid_r2_learned, "random": resid_r2_rand},
        "cross_cos": cross_cos,
    }, mod_mean, resid_mean


def run_vllm_group(model_path, specs, ds, items, prompts, sampling, packed, resid_mean):
    from vllm import LLM
    llm = LLM(
        model=model_path, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False, seed=9999,
    )
    hook_holder = {"handles": []}

    def clear_hooks(m):
        for h in hook_holder["handles"]:
            h.remove()
        hook_holder["handles"] = []

    def install(mode, sign=1.0, scale=1.0, layers=None, rvec=resid_mean):
        llm.apply_model(clear_hooks)
        if mode == "none":
            return
        def reg(m):
            dev = next(m.parameters()).device
            dt = next(m.parameters()).dtype
            if mode == "mod_bias":
                for l, layer in enumerate(m.model.layers):
                    if layers is not None and l not in layers:
                        continue
                    for mod, b_cpu in [
                        (layer.self_attn.qkv_proj, packed[l]["qkv"]),
                        (layer.self_attn.o_proj, packed[l]["o"]),
                        (layer.mlp.gate_up_proj, packed[l]["gate_up"]),
                        (layer.mlp.down_proj, packed[l]["down"]),
                    ]:
                        b = (sign * scale * b_cpu).to(device=dev, dtype=dt)
                        def mk(b=b):
                            def h(mod, inp, out):
                                return (out[0] + b,) + out[1:] if isinstance(out, tuple) else out + b
                            return h
                        hook_holder["handles"].append(mod.register_forward_hook(mk()))
            elif mode == "resid":
                for l, layer in enumerate(m.model.layers):
                    if layers is not None and l not in layers:
                        continue
                    v = (sign * scale * rvec[l]).to(device=dev, dtype=dt)
                    def mk(v=v):
                        def h(mod, inp, out):
                            return (out[0] + v, out[1])
                        return h
                    hook_holder["handles"].append(layer.register_forward_hook(mk()))
        llm.apply_model(reg)

    res = {}
    for sname, sp in specs:
        ts = time.time()
        install(sp["mode"], sign=sp.get("sign", 1.0), scale=sp.get("scale", 1.0),
                layers=sp.get("layers", None), rvec=sp.get("rvec", resid_mean))
        outs = llm.chat(prompts, sampling, use_tqdm=False)
        resps = [o.outputs[0].text for o in outs]
        m, rows = elv.score("basic_arithmetic", ds, items, resps)
        m["mean_chars"] = sum(len(r["response"]) for r in rows) / len(rows)
        m["cutoff_rate"] = sum("</think>" not in r["response"] for r in rows) / len(rows)
        m["elapsed_s"] = round(time.time() - ts, 1)
        json.dump({"metrics": m, "samples": rows}, open(f"{OUT}/eval/{sname}.json", "w"), indent=1)
        res[sname] = m
        print(f"  {sname:24s} | acc={m['acc']:.3f}  strict={m['acc_strict']:.3f}  fmt={m['format_rate']:.2f}  cut={m['cutoff_rate']:.2f}  chars={m['mean_chars']:.0f}  ({m['elapsed_s']:.0f}s)", flush=True)

    llm.apply_model(clear_hooks)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    t0 = time.time()
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    from vllm import SamplingParams

    ds = reasoning_gym.create_dataset("basic_arithmetic", size=200, seed=9999)
    items = list(ds)
    prompts = [
        [{"role": "system", "content": elv.SYSTEM_PROMPT},
         {"role": "user", "content": it["question"]}]
        for it in items
    ]
    sampling = SamplingParams(temperature=0.1, max_tokens=1024, seed=9999)

    # Step 1: Score full_ft first to get its cached responses for Step 2 extraction
    print("\n=== STEP 1: Score full_ft baseline on basic_arithmetic (N=200) ===", flush=True)
    r_ft_init = run_vllm_group(FULLFT_MODEL, [("full_ft", dict(mode="none"))], ds, items, prompts, sampling, None, None)

    # Step 2: Exact full-FT Constant Nudge extraction
    print("\n=== STEP 2: Full-FT Representation Decomposition ===", flush=True)
    ext_summary, mod_mean, resid_mean = extract_fullft(f"{OUT}/eval/full_ft.json", n_extract=48, max_resp=512)
    torch.save({"mod_mean": mod_mean, "resid_mean": resid_mean}, f"{OUT}/static_vectors.pt")

    packed = {}
    for l in range(L):
        packed[l] = {
            "qkv": torch.cat([mod_mean[(l, "self_attn.q_proj")],
                              mod_mean[(l, "self_attn.k_proj")],
                              mod_mean[(l, "self_attn.v_proj")]], dim=0),
            "o": mod_mean[(l, "self_attn.o_proj")],
            "gate_up": torch.cat([mod_mean[(l, "mlp.gate_proj")],
                                  mod_mean[(l, "mlp.up_proj")]], dim=0),
            "down": mod_mean[(l, "mlp.down_proj")],
        }
    gen = torch.Generator().manual_seed(12345)
    rand_rm = torch.randn(resid_mean.shape, generator=gen)
    rand_rm = rand_rm / rand_rm.norm(dim=-1, keepdim=True).clamp_min(1e-12) * resid_mean.norm(dim=-1, keepdim=True)

    # Step 3a: Causal evals on base model
    base_specs = [
        ("base",                  dict(mode="none")),
        ("rand_resid_steer",      dict(mode="resid", rvec=rand_rm, scale=1.0)),
        ("resid_steer_all",       dict(mode="resid", rvec=resid_mean, scale=1.0)),
        ("resid_steer_0.5",       dict(mode="resid", rvec=resid_mean, scale=0.5)),
        ("resid_steer_1.5",       dict(mode="resid", rvec=resid_mean, scale=1.5)),
        ("resid_steer_q1",        dict(mode="resid", rvec=resid_mean, scale=1.0, layers=set(range(9, 18)))),
        ("static_mod_bias",       dict(mode="mod_bias", sign=1.0, scale=1.0)),
    ]
    if os.path.exists(PRIOR_VECS):
        pv = torch.load(PRIOR_VECS, map_location="cpu", weights_only=False)["resid_mean"]
        if "countdown_r8|countdown" in pv:
            base_specs.append(("cross_cnt_resid_steer", dict(mode="resid", rvec=pv["countdown_r8|countdown"], scale=1.0)))
    if os.path.exists(LEG_VECS):
        lv = torch.load(LEG_VECS, map_location="cpu", weights_only=False)
        lk = next(iter(lv))
        base_specs.append(("cross_leg_resid_steer", dict(mode="resid", rvec=lv[lk]["resid_mean"], scale=1.0)))

    print("\n=== STEP 3a: Causal Steering on Base Model (basic_arithmetic, N=200) ===", flush=True)
    r_base = run_vllm_group(BASE_MODEL, base_specs, ds, items, prompts, sampling, packed, resid_mean)

    # Step 3b: Causal subtraction (necessity + debiasing) on full_ft model
    ft_specs = [
        ("full_minus_resid_mean", dict(mode="resid", sign=-1.0, scale=1.0, rvec=resid_mean)),
        ("cond_only",             dict(mode="mod_bias", sign=-1.0, scale=1.0)),
    ]
    print("\n=== STEP 3b: Causal Subtraction on Full-FT Model (basic_arithmetic, N=200) ===", flush=True)
    r_ft_sub = run_vllm_group(FULLFT_MODEL, ft_specs, ds, items, prompts, sampling, packed, resid_mean)

    causal = {}
    causal.update(r_base)
    causal.update(r_ft_init)
    causal.update(r_ft_sub)
    json.dump({"extract": ext_summary, "causal": causal}, open(f"{OUT}/summary.json", "w"), indent=2)
    print(f"\nALL DONE in {(time.time()-t0)/60:.1f} min -> {OUT}/summary.json")


if __name__ == "__main__":
    main()
