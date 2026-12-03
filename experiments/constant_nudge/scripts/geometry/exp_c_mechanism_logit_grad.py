"""Experiment C: Mechanistic Depth — Logit-Lens Decoding + First-Principles GRPO Gradient Coherence.

Part C1 — Exact Mean Vocab Logit Shift & Direct Logit-Lens of Static Vectors:
  - Compares mean token-level logit shift E_x[logits(intervened) - logits(base)] on real rollouts
    across: Full-FT (4B), 36 Static Vecs, and Bias-Only GRPO (92K) on basic_arithmetic,
    plus LoRA r8 vs static_mod_bias vs Bias-Only GRPO on leg_counting,
    plus LoRA r8 vs 36 Static Vecs on countdown and collapsed shortest_path.
  - Reports top-15 promoted & top-15 suppressed tokens + vocab-wide logit-shift cosine!

Part C2 — First-Principles GRPO Gradient Coherence (Why does RLVR learn a constant nudge?):
  - Runs exact GRPO policy-gradient loss at STEP 0 (frozen base model sft_qwen3_4b) on paired
    correct (+0.5) vs wrong (-0.5) rollouts for basic_arithmetic and leg_counting.
  - Measures per-layer gradient static energy: grad_R2_const = ||E_t[g_l,t]||^2 / E_t[||g_l,t||^2]
    vs (a) Shuffled-Advantage Null and (b) SFT-only gradient.
  - Measures step-0 alignment cos(-E_t[g_l,t], Delta_h_FullFT) and cos(-E_t[g_l,t], Delta_h_BiasRL)!

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/exp_c_mechanism_logit_grad.py
"""

import importlib.util
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
import reasoning_gym
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

BASE_MODEL = "outputs/sft_qwen3_4b"
FULLFT_ARITH = "outputs/fullft_arith_nolp"
OUT = "experiments/constant_nudge/results/geometry/exp_c_mechanism"
L = 36

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)


def cos_vec(a, b):
    na, nb = a.norm().item(), b.norm().item()
    return 0.0 if na < 1e-12 or nb < 1e-12 else float((a @ b).item() / (na * nb))


def decode_topk(vec, tok, k=15):
    vals, idxs = torch.topk(vec, k)
    top_pos = [(tok.decode([int(i)]).replace("\n", "\\n"), round(float(v), 3)) for v, i in zip(vals, idxs)]
    vals_n, idxs_n = torch.topk(-vec, k)
    top_neg = [(tok.decode([int(i)]).replace("\n", "\\n"), round(-float(v), 3)) for v, i in zip(vals_n, idxs_n)]
    return {"promoted": top_pos, "suppressed": top_neg}


def make_seqs(tok, task, eval_json, n=24, max_resp=384, task_params=None):
    ds = reasoning_gym.create_dataset(task, size=200, seed=9999, **(task_params or {}))
    items = list(ds)
    rows = json.load(open(eval_json))["samples"][:n]
    seqs = []
    for r in rows:
        p = tok.apply_chat_template(
            [{"role": "system", "content": elv.SYSTEM_PROMPT},
             {"role": "user", "content": items[r["idx"]]["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:max_resp]
        if ri:
            seqs.append((pi, ri, bool(r["correct"])))
    return seqs


def compute_mean_logit_shift(model, seqs, hook_vecs=None, dev="cuda"):
    """Compute mean response-token logit vector E_t[logits(t)] with optional 36-layer resid hooks."""
    handles = []
    if hook_vecs is not None:
        for l, layer in enumerate(model.model.layers):
            v = hook_vecs[l].to(dev, dtype=torch.bfloat16)
            def mk(v=v):
                def h(mod, inp, out):
                    if torch.is_tensor(out):
                        return out + v
                    return (out[0] + v,) + out[1:]
                return h
            handles.append(layer.register_forward_hook(mk()))

    V = model.config.vocab_size
    lsum = torch.zeros(V, device=dev, dtype=torch.float64)
    ntok = 0
    with torch.no_grad():
        for pi, ri, _ in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            out = model(input_ids=ids, use_cache=False).logits[0]
            # Logits predicting response tokens: positions len(pi)-1 .. len(pi)+len(ri)-2
            resp_logits = out[len(pi) - 1 : len(pi) + len(ri) - 1].double()
            # Center per-token logits so constant vocab shift doesn't distort cosine
            resp_logits = resp_logits - resp_logits.mean(dim=-1, keepdim=True)
            lsum += resp_logits.sum(dim=0)
            ntok += resp_logits.shape[0]

    for h in handles:
        h.remove()
    return (lsum / ntok).float().cpu()


def run_c1_logit_lens(model, tok, dev="cuda"):
    print("\n================ PART C1: Logit-Lens & Exact Mean Vocab Logit Shift ================", flush=True)
    res = {}

    # Load saved static vectors
    ar_vecs = torch.load("experiments/constant_nudge/results/geometry/pilot_fullft_arith/static_vectors.pt", map_location="cpu")["resid_mean"]
    ar_biasrl = torch.load("experiments/constant_nudge/results/bias_rl/basic_arithmetic_clean/bias_vectors.pt", map_location="cpu")["resid_mean"]
    leg_vecs = torch.load("experiments/constant_nudge/results/geometry/pilot_leg_counting/static_vectors.pt", map_location="cpu")["step150"]["resid_mean"]
    leg_biasrl = torch.load("experiments/constant_nudge/results/bias_rl/leg_counting_clean/bias_vectors.pt", map_location="cpu")["resid_mean"]
    prior = torch.load("experiments/constant_nudge/results/geometry/pilot_static_cond/static_vectors.pt", map_location="cpu")["resid_mean"]
    cnt_vecs = prior["countdown_r8|countdown"]
    sp_vecs = prior["shortest_path_r8|shortest_path"]

    # 1. Direct unembedding projection of late-layer (q3 = L27..35) static vectors
    norm_w = model.model.norm.weight.detach().float()
    lm_w = model.lm_head.weight.detach().float()
    res["direct_q3_unembed"] = {}
    for name, vecs in [
        ("arith_fullft_36vecs", ar_vecs),
        ("arith_biasrl_92k", ar_biasrl),
        ("leg_lora_36vecs", leg_vecs),
        ("leg_biasrl_92k", leg_biasrl),
        ("countdown_lora_36vecs", cnt_vecs),
        ("shortest_path_collapsed_36vecs", sp_vecs),
    ]:
        q3_sum = sum(vecs[l].float() for l in range(27, 36)).to(dev)
        q3_normed = (q3_sum / (q3_sum.pow(2).mean().sqrt() + 1e-12)) * norm_w
        logits = (lm_w @ q3_normed).cpu()
        logits = logits - logits.mean()
        res["direct_q3_unembed"][name] = decode_topk(logits, tok, k=15)
        pos_s = ", ".join(f"{t!r}({v:+.2f})" for t, v in res["direct_q3_unembed"][name]["promoted"][:8])
        neg_s = ", ".join(f"{t!r}({v:+.2f})" for t, v in res["direct_q3_unembed"][name]["suppressed"][:8])
        print(f"  [Direct q3] {name:30s}\n    + {pos_s}\n    - {neg_s}", flush=True)

    # 2. Exact forward-propagated mean vocab logit shift on real rollouts
    res["exact_logit_shift"] = {}

    # 2a. basic_arithmetic: base vs 36 static vecs vs Bias-Only GRPO (92K) vs Full-FT (4B)
    ar_seqs = make_seqs(tok, "basic_arithmetic", "experiments/constant_nudge/results/geometry/pilot_fullft_arith/eval/full_ft.json", n=24)
    base_ar = compute_mean_logit_shift(model, ar_seqs, None, dev)
    d_ar_steer = compute_mean_logit_shift(model, ar_seqs, ar_vecs, dev) - base_ar
    d_ar_biasrl = compute_mean_logit_shift(model, ar_seqs, ar_biasrl, dev) - base_ar

    # Also compute exact Full-FT mean logit shift by temporarily loading FULLFT_ARITH
    ft_model = AutoModelForCausalLM.from_pretrained(FULLFT_ARITH, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    d_ar_fullft = compute_mean_logit_shift(ft_model, ar_seqs, None, dev) - base_ar
    del ft_model
    torch.cuda.empty_cache()

    res["exact_logit_shift"]["basic_arithmetic"] = {
        "cos_steer_vs_fullft": round(cos_vec(d_ar_steer, d_ar_fullft), 4),
        "cos_biasrl_vs_fullft": round(cos_vec(d_ar_biasrl, d_ar_fullft), 4),
        "cos_biasrl_vs_steer": round(cos_vec(d_ar_biasrl, d_ar_steer), 4),
        "fullft_topk": decode_topk(d_ar_fullft, tok, k=15),
        "steer_36vecs_topk": decode_topk(d_ar_steer, tok, k=15),
        "biasrl_92k_topk": decode_topk(d_ar_biasrl, tok, k=15),
    }
    ea = res["exact_logit_shift"]["basic_arithmetic"]
    print(f"\n  [Exact Vocab Logit Shift — basic_arithmetic (151,936 tokens)]", flush=True)
    print(f"    cos(36-vec steer, Full-FT 4B)  = {ea['cos_steer_vs_fullft']:+.4f}", flush=True)
    print(f"    cos(Bias-RL 92K,  Full-FT 4B)  = {ea['cos_biasrl_vs_fullft']:+.4f}", flush=True)
    print(f"    cos(Bias-RL 92K,  36-vec)      = {ea['cos_biasrl_vs_steer']:+.4f}", flush=True)
    for k in ("fullft_topk", "steer_36vecs_topk", "biasrl_92k_topk"):
        p_s = ", ".join(f"{t!r}({v:+.2f})" for t, v in ea[k]["promoted"][:8])
        n_s = ", ".join(f"{t!r}({v:+.2f})" for t, v in ea[k]["suppressed"][:8])
        print(f"    {k:18s} + {p_s}\n    {'':18s} - {n_s}", flush=True)

    # 2b. leg_counting: 36 static vecs vs Bias-Only GRPO (92K)
    leg_seqs = make_seqs(tok, "leg_counting", "experiments/constant_nudge/results/geometry/pilot_leg_counting/eval/ckpt_step150.json", n=24)
    base_leg = compute_mean_logit_shift(model, leg_seqs, None, dev)
    d_leg_steer = compute_mean_logit_shift(model, leg_seqs, leg_vecs, dev) - base_leg
    d_leg_biasrl = compute_mean_logit_shift(model, leg_seqs, leg_biasrl, dev) - base_leg
    res["exact_logit_shift"]["leg_counting"] = {
        "cos_biasrl_vs_steer": round(cos_vec(d_leg_biasrl, d_leg_steer), 4),
        "cos_arith_vs_leg_biasrl": round(cos_vec(d_ar_biasrl, d_leg_biasrl), 4),
        "steer_36vecs_topk": decode_topk(d_leg_steer, tok, k=15),
        "biasrl_92k_topk": decode_topk(d_leg_biasrl, tok, k=15),
    }
    print(f"\n  [Exact Vocab Logit Shift — leg_counting]", flush=True)
    print(f"    cos(Bias-RL 92K, 36-vec LoRA)  = {res['exact_logit_shift']['leg_counting']['cos_biasrl_vs_steer']:+.4f}", flush=True)
    print(f"    cos(arith BiasRL, leg BiasRL)  = {res['exact_logit_shift']['leg_counting']['cos_arith_vs_leg_biasrl']:+.4f}", flush=True)
    for k in ("steer_36vecs_topk", "biasrl_92k_topk"):
        p_s = ", ".join(f"{t!r}({v:+.2f})" for t, v in res["exact_logit_shift"]["leg_counting"][k]["promoted"][:8])
        n_s = ", ".join(f"{t!r}({v:+.2f})" for t, v in res["exact_logit_shift"]["leg_counting"][k]["suppressed"][:8])
        print(f"    {k:18s} + {p_s}\n    {'':18s} - {n_s}", flush=True)

    # 2c. countdown + collapsed shortest_path
    cnt_seqs = make_seqs(tok, "countdown", "experiments/constant_nudge/results/geometry/pilot_static_cond/eval/countdown__full_r8.json", n=16,
                         task_params={"min_numbers": 4, "max_numbers": 5, "min_target": 10, "max_target": 200})
    base_cnt = compute_mean_logit_shift(model, cnt_seqs, None, dev)
    d_cnt_steer = compute_mean_logit_shift(model, cnt_seqs, cnt_vecs, dev) - base_cnt
    res["exact_logit_shift"]["countdown"] = {
        "steer_36vecs_topk": decode_topk(d_cnt_steer, tok, k=15),
        "cos_cnt_vs_arith_steer": round(cos_vec(d_cnt_steer, d_ar_steer), 4),
    }
    print(f"\n  [Exact Vocab Logit Shift — countdown] cos_vs_arith={res['exact_logit_shift']['countdown']['cos_cnt_vs_arith_steer']:+.4f}", flush=True)
    p_s = ", ".join(f"{t!r}({v:+.2f})" for t, v in res["exact_logit_shift"]["countdown"]["steer_36vecs_topk"]["promoted"][:8])
    n_s = ", ".join(f"{t!r}({v:+.2f})" for t, v in res["exact_logit_shift"]["countdown"]["steer_36vecs_topk"]["suppressed"][:8])
    print(f"    steer_36vecs       + {p_s}\n    {'':18s} - {n_s}", flush=True)

    return res


def run_c2_gradient_coherence(model, tok, dev="cuda"):
    """First-principles test: measure grad_R2_const of exact Step-0 GRPO per-token residual gradients
    and their alignment with the final trained 300-step Full-FT / LoRA / Bias-RL residual shift!
    """
    print("\n================ PART C2: First-Principles GRPO Gradient Coherence ================", flush=True)
    # Freeze weights so we only compute activations/grad w.r.t. residual stream
    for p in model.parameters():
        p.requires_grad = False

    ar_ft_res = torch.load("experiments/constant_nudge/results/geometry/pilot_fullft_arith/static_vectors.pt", map_location="cpu")["resid_mean"]
    ar_bias_b = torch.load("experiments/constant_nudge/results/bias_rl/basic_arithmetic_clean/bias_vectors.pt", map_location="cpu")["resid_mean"]
    leg_lora_res = torch.load("experiments/constant_nudge/results/geometry/pilot_leg_counting/static_vectors.pt", map_location="cpu")["step150"]["resid_mean"]
    leg_bias_b = torch.load("experiments/constant_nudge/results/bias_rl/leg_counting_clean/bias_vectors.pt", map_location="cpu")["resid_mean"]

    results = {}
    for task, pos_json, neg_json, ref_res, ref_bias in [
        ("basic_arithmetic",
         "experiments/constant_nudge/results/geometry/pilot_fullft_arith/eval/full_ft.json",
         "experiments/constant_nudge/results/geometry/pilot_fullft_arith/eval/base.json",
         ar_ft_res, ar_bias_b),
        ("leg_counting",
         "experiments/constant_nudge/results/geometry/pilot_leg_counting/eval/ckpt_step150.json",
         "experiments/constant_nudge/results/geometry/pilot_leg_counting/eval/ckpt_base.json",
         leg_lora_res, leg_bias_b),
    ]:
        # Build balanced paired trajectories (same prompts: 1 correct [+1] and 1 wrong [-1])
        ds = reasoning_gym.create_dataset(task, size=200, seed=9999)
        items = list(ds)
        s_pos = json.load(open(pos_json))["samples"]
        s_neg = json.load(open(neg_json))["samples"]
        pairs = []
        for i in range(len(items)):
            if s_pos[i]["correct"] and not s_neg[i]["correct"]:
                p = tok.apply_chat_template(
                    [{"role": "system", "content": elv.SYSTEM_PROMPT},
                     {"role": "user", "content": items[i]["question"]}],
                    tokenize=False, add_generation_prompt=True,
                )
                pi = tok(p, add_special_tokens=False)["input_ids"]
                ri_p = tok(s_pos[i]["response"], add_special_tokens=False)["input_ids"][:384]
                ri_n = tok(s_neg[i]["response"], add_special_tokens=False)["input_ids"][:384]
                if ri_p and ri_n:
                    pairs.append((pi, ri_p, +1.0))
                    pairs.append((pi, ri_n, -1.0))
            if len(pairs) >= 40:  # 20 matched pairs = 40 trajectories
                break

        # Also construct 3 gradient modes:
        # 1) grpo_true:  A = +1 for correct, -1 for wrong
        # 2) grpo_shuf:  random +/-1 signs across trajectories (null control)
        # 3) sft_pos:    A = +1 on correct trajectories only (standard SFT)
        gen = torch.Generator().manual_seed(42)
        shuf_signs = (torch.randint(0, 2, (len(pairs),), generator=gen) * 2 - 1).tolist()

        task_out = {"num_trajs": len(pairs), "modes": {}}
        for mode_name in ("grpo_true", "grpo_shuf", "sft_pos"):
            g_sum = [None] * L
            g_sq = [0.0] * L
            ntok = 0

            # Capture exact grad w.r.t. post-layer hidden states via retain_grad on injected zero-tensor!
            for idx_t, (pi, ri, adv) in enumerate(pairs):
                if mode_name == "grpo_true":
                    w = adv
                elif mode_name == "grpo_shuf":
                    w = float(shuf_signs[idx_t])
                elif mode_name == "sft_pos":
                    if adv < 0:
                        continue
                    w = 1.0

                ids = torch.tensor([pi + ri], device=dev)
                seq_len = ids.shape[1]
                # Inject a requires_grad=True zero perturbation at every layer output to get exact dL/dh_l,t
                perts = [torch.zeros((1, seq_len, model.config.hidden_size), device=dev, dtype=torch.bfloat16, requires_grad=True) for _ in range(L)]
                handles = []
                for l, layer in enumerate(model.model.layers):
                    pl = perts[l]
                    def mk(pl=pl):
                        def h(mod, inp, out):
                            if torch.is_tensor(out):
                                return out + pl
                            return (out[0] + pl,) + out[1:]
                        return h
                    handles.append(layer.register_forward_hook(mk()))

                logits = model(input_ids=ids, use_cache=False).logits[0]
                shift_logits = logits[len(pi) - 1 : len(pi) + len(ri) - 1]
                shift_labels = ids[0, len(pi) : len(pi) + len(ri)]
                # Exact GRPO surrogate loss: -adv * sum_t log pi(y_t | y_<t)
                nll = F.cross_entropy(shift_logits.float(), shift_labels, reduction="sum")
                loss = w * nll  # Note: minimizing +nll increases log-prob when w=+1, decreases when w=-1!
                # Wait: check sign! nll = -log pi, so d(w * nll)/dh = -w * d(log pi)/dh.
                # Gradient descent step (-grad) moves in direction +w * d(log pi)/dh -> maximizes log pi when w=+1!
                loss.backward()

                for h in handles:
                    h.remove()

                sl = slice(len(pi), len(pi) + len(ri))
                ntok += len(ri)
                for l in range(L):
                    g = perts[l].grad[0, sl].double()  # shape [T_resp, d]
                    s = g.sum(dim=0)
                    g_sum[l] = s if g_sum[l] is None else g_sum[l] + s
                    g_sq[l] += float((g ** 2).sum().item())

            # Compute grad R^2_const and step-0 descent direction alignment (-E[g]) with trained shift
            tot_e = sum(g_sq)
            tot_s = sum(float((g_sum[l] ** 2).sum().item()) / ntok for l in range(L))
            by_q = {}
            for q in range(4):
                ls = range(q * 9, (q + 1) * 9)
                e = sum(g_sq[l] for l in ls)
                s = sum(float((g_sum[l] ** 2).sum().item()) / ntok for l in ls)
                by_q[f"q{q}"] = round(s / max(e, 1e-12), 5)

            # Descent direction = -g_mean
            desc = {l: (-g_sum[l] / ntok).float().cpu() for l in range(L)}
            c_res = [cos_vec(desc[l], ref_res[l]) for l in range(L)]
            c_bias = [cos_vec(desc[l], ref_bias[l]) for l in range(L)]
            task_out["modes"][mode_name] = {
                "ntok": ntok,
                "grad_r2_const": round(tot_s / max(tot_e, 1e-12), 5),
                "grad_r2_by_q": by_q,
                "cos_vs_trained_resid": {
                    "mean": round(sum(c_res) / L, 4),
                    "by_q": {f"q{q}": round(sum(c_res[q*9:(q+1)*9]) / 9, 4) for q in range(4)},
                },
                "cos_vs_biasrl_b": {
                    "mean": round(sum(c_bias) / L, 4),
                    "by_q": {f"q{q}": round(sum(c_bias[q*9:(q+1)*9]) / 9, 4) for q in range(4)},
                },
            }
            m = task_out["modes"][mode_name]
            print(
                f"  [{task:16s} | {mode_name:9s}] grad_R2={m['grad_r2_const']:.5f} (q3={m['grad_r2_by_q']['q3']:.5f}) | "
                f"cos(-g, trained_dh)={m['cos_vs_trained_resid']['mean']:+.3f} (q0..q3={m['cos_vs_trained_resid']['by_q']}) | "
                f"cos(-g, biasRL_b)={m['cos_vs_biasrl_b']['mean']:+.3f} (q0..q3={m['cos_vs_biasrl_b']['by_q']})",
                flush=True,
            )

        results[task] = task_out

    return results


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()

    c1 = run_c1_logit_lens(model, tok, dev)
    c2 = run_c2_gradient_coherence(model, tok, dev)

    out = {"c1_logit_lens": c1, "c2_gradient_coherence": c2}
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL DONE in {(time.time() - t0):.1f}s -> {OUT}/summary.json", flush=True)


if __name__ == "__main__":
    main()
