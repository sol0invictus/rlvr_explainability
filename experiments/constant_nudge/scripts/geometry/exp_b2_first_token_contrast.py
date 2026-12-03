"""Surgical first-token vs mid-CoT token-position contrast (directly testing Sinii et al. 2509.06608).

Tests:
  - prefill_only (controls prompt KV + sampling of generated token 0)
  - prefill_plus_first_4 (controls prompt KV + generated tokens 0..4)
  - first_4_gen (generated tokens 1..4 only)
  - decode_only (all generated tokens, no prefill)
  - after_32_gen (only after 32 generated tokens)
  - all (full steering)
Across:
  1. Qwen3-4B basic_arithmetic (4B Full-FT extracted 36 residual vectors, N=200)
  2. Qwen3-4B leg_counting (LoRA r=8 extracted 252 mod biases, N=200)
  3. Qwen3-4B MATH-500 (LoRA r=8 extracted 36 residual vectors, N=200)
"""

import importlib.util
import json
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import reasoning_gym
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)

sys.path.insert(0, os.path.join(HERE, "..", "real_math"))
import pilot_math as pm

BASE_MODEL = "outputs/sft_qwen3_4b"
OUT = "experiments/constant_nudge/results/geometry/exp_b2_first_token"
L = 36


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


def install_pos_hooks(llm, kind, vectors, mode, state):
    def _setup(model):
        if hasattr(model, "_cn_handles"):
            for h in model._cn_handles:
                h.remove()
        model._cn_handles = []
        if kind is None:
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
    llm.apply_model(_setup)


def eval_rg_chunked(llm, task, ds, items, prompts, max_tokens, kind, vectors, mode, chunk_size=32):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=max_tokens, seed=9999)
    state = {"chunk_n": chunk_size, "is_prefill": True, "gen_step": 0}
    install_pos_hooks(llm, kind, vectors, mode, state)
    t0 = time.time()
    all_texts, cutoffs = [], 0
    for start in range(0, len(prompts), chunk_size):
        batch = prompts[start:start + chunk_size]
        state["chunk_n"] = len(batch)
        state["is_prefill"] = True
        state["gen_step"] = 0
        outs = llm.generate(batch, sp, use_tqdm=False)
        for o in outs:
            all_texts.append(o.outputs[0].text)
            if o.outputs[0].finish_reason == "length":
                cutoffs += 1
    metrics, _ = elv.score(task, ds, items, all_texts)
    metrics["cutoff_rate"] = round(cutoffs / len(prompts), 4)
    metrics["mean_chars"] = round(sum(len(t) for t in all_texts) / len(all_texts), 1)
    metrics["elapsed_s"] = round(time.time() - t0, 1)
    return metrics


def eval_math_chunked(llm, items, prompts, max_tokens, kind, vectors, mode, chunk_size=32):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=max_tokens, seed=9999)
    state = {"chunk_n": chunk_size, "is_prefill": True, "gen_step": 0}
    install_pos_hooks(llm, kind, vectors, mode, state)
    t0 = time.time()
    all_texts, all_outs = [], []
    for start in range(0, len(prompts), chunk_size):
        batch = prompts[start:start + chunk_size]
        state["chunk_n"] = len(batch)
        state["is_prefill"] = True
        state["gen_step"] = 0
        outs = llm.generate(batch, sp, use_tqdm=False)
        for o in outs:
            all_texts.append(o.outputs[0].text)
            all_outs.append(o)
    res, _ = pm.score_math(items, all_texts, all_outs)
    res["elapsed_s"] = round(time.time() - t0, 1)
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
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    arith_vecs = torch.load("experiments/constant_nudge/results/geometry/pilot_fullft_arith/static_vectors.pt", map_location="cpu", weights_only=False)["resid_mean"]
    leg_vecs = torch.load("experiments/constant_nudge/results/geometry/pilot_leg_counting/static_vectors.pt", map_location="cpu", weights_only=False)["step150"]["mod_mean"]
    math_vecs = torch.load("experiments/constant_nudge/results/real_math/pilot_math500/static_vectors.pt", map_location="cpu", weights_only=False)["resid_mean"]

    from vllm import LLM
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.78, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )

    out = {}

    # 1. basic_arithmetic (Full-FT 36 resid vecs, N=200)
    print("\n=== basic_arithmetic (Full-FT 36 resid vecs, N=200) ===", flush=True)
    ds_a, items_a, prompts_a = make_prompts(tok, "basic_arithmetic", 200)
    out["basic_arithmetic_fullft"] = {}
    for mode in ("prefill_only", "prefill_plus_first_4", "first_4_gen"):
        m = eval_rg_chunked(llm, "basic_arithmetic", ds_a, items_a, prompts_a, 1024, "resid", arith_vecs, mode)
        out["basic_arithmetic_fullft"][mode] = m
        print(f"  {mode:22s}: acc={m['acc']:.4f} strict={m['acc_strict']:.4f} chars={m['mean_chars']:.0f} ({m['elapsed_s']}s)", flush=True)

    # 2. leg_counting (LoRA mod_bias, N=200)
    print("\n=== leg_counting (LoRA mod_bias, N=200) ===", flush=True)
    ds_l, items_l, prompts_l = make_prompts(tok, "leg_counting", 200)
    out["leg_counting_lora"] = {}
    for mode in ("prefill_only", "prefill_plus_first_4", "first_4_gen"):
        m = eval_rg_chunked(llm, "leg_counting", ds_l, items_l, prompts_l, 1024, "mod_bias", leg_vecs, mode)
        out["leg_counting_lora"][mode] = m
        print(f"  {mode:22s}: acc={m['acc']:.4f} strict={m['acc_strict']:.4f} chars={m['mean_chars']:.0f} ({m['elapsed_s']}s)", flush=True)

    # 3. MATH-500 (LoRA 36 resid vecs, N=200 — complete sweep!)
    print("\n=== MATH-500 (LoRA 36 resid vecs, N=200) ===", flush=True)
    items_m, prompts_m = pm.load_math500(tok, n=200)
    out["math500_lora"] = {}
    for mode in ("prefill_only", "prefill_plus_first_4", "first_4_gen", "decode_only", "after_32_gen", "all"):
        m = eval_math_chunked(llm, items_m, prompts_m, 1536, "resid", math_vecs, mode)
        out["math500_lora"][mode] = m
        print(f"  {mode:22s}: acc={m['acc']:.4f} strict={m['acc_strict']:.4f} chars={m['mean_chars']:.0f} ({m['elapsed_s']}s)", flush=True)

    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT}/summary.json", flush=True)


if __name__ == "__main__":
    main()
