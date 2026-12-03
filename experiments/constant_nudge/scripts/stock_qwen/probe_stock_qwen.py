"""Probe stock Qwen/Qwen3-4B-Instruct-2507 (zero custom SFT!) on leg_counting, basic_arithmetic, and MATH-500,
plus measure per-layer base residual RMS for depth-normalized Bias-Only GRPO.
"""

import gc
import importlib.util
import json
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import reasoning_gym
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)

sys.path.insert(0, os.path.join(HERE, "..", "real_math"))
import pilot_math as pm

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
OUT = "experiments/constant_nudge/results/stock_qwen/probe"
L = 36


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    # 1. Baseline vLLM probes (N=100 each)
    from vllm import LLM, SamplingParams
    llm = LLM(
        model=MODEL_ID, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.75, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999)
    res = {}
    sample_texts = []

    for task, tparams in (
        ("leg_counting", {}),
        ("basic_arithmetic", {}),
        ("countdown", {"min_numbers": 4, "max_numbers": 5, "max_value": 100}),
    ):
        ds = reasoning_gym.create_dataset(task, size=100, seed=9999, **tparams)
        items = list(ds)
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": elv.SYSTEM_PROMPT},
                 {"role": "user", "content": it["question"]}],
                tokenize=False, add_generation_prompt=True,
            )
            for it in items
        ]
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        m, rows = elv.score(task, ds, items, texts)
        m["cutoff_rate"] = round(sum(1 for o in outs if o.outputs[0].finish_reason == "length") / len(outs), 4)
        m["mean_chars"] = round(sum(len(t) for t in texts) / len(texts), 1)
        m["elapsed_s"] = round(time.time() - t0, 1)
        res[task] = m
        print(f"  [stock Qwen3-4B-Instruct] {task:18s} acc={m['acc']:.3f} strict={m['acc_strict']:.3f} fmt={m['format_rate']:.3f} cut={m['cutoff_rate']:.3f} chars={m['mean_chars']:.0f}", flush=True)
        if task == "leg_counting":
            for p, t in zip(prompts[:20], texts[:20]):
                sample_texts.append((p, t))

    # MATH-500 probe (N=100)
    items_m, prompts_m = pm.load_math500(tok, n=100)
    sp_m = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1536, seed=9999)
    t0 = time.time()
    outs_m = llm.generate(prompts_m, sp_m, use_tqdm=False)
    texts_m = [o.outputs[0].text for o in outs_m]
    mm, _ = pm.score_math(items_m, texts_m, outs_m)
    mm["elapsed_s"] = round(time.time() - t0, 1)
    res["math500_n100"] = mm
    print(f"  [stock Qwen3-4B-Instruct] {'math500_n100':18s} acc={mm['acc']:.3f} strict={mm['acc_strict']:.3f} fmt={mm['format_rate']:.3f} cut={mm['cutoff_rate']:.3f} chars={mm['mean_chars']:.0f}", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Measure base_resid_rms via HF forward on 20 leg_counting completions
    print("\nMeasuring stock Qwen3-4B-Instruct base_resid_rms...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    cur = {"mask": None}
    sq = [0.0] * L
    handles = []
    for l, layer in enumerate(model.model.layers):
        def mk(l=l):
            def h(mod, inp, out):
                h_out = (out[0] if isinstance(out, tuple) else out)[0][cur["mask"]].double()
                sq[l] += float((h_out ** 2).sum().item())
            return h
        handles.append(layer.register_forward_hook(mk()))

    ntok = 0
    with torch.no_grad():
        for p, t in sample_texts:
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ri = tok(t, add_special_tokens=False)["input_ids"][:512]
            if not ri:
                continue
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            ntok += len(ri)
            model(input_ids=ids, use_cache=False)
    for h in handles:
        h.remove()
    d_model = model.config.hidden_size
    base_rms = [round((sq[l] / (ntok * d_model)) ** 0.5, 5) for l in range(L)]
    with open(f"{OUT}/base_resid_rms.json", "w") as f:
        json.dump(base_rms, f, indent=2)
    res["base_resid_rms_preview"] = {"L0": base_rms[0], "L17": base_rms[17], "L35": base_rms[35], "ntok": ntok}
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"  base_resid_rms: L0={base_rms[0]:.3f} L17={base_rms[17]:.3f} L35={base_rms[35]:.3f} (ntok={ntok})", flush=True)


if __name__ == "__main__":
    main()
