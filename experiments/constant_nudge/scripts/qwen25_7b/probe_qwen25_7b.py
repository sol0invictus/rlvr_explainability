"""Download and probe stock Qwen/Qwen2.5-7B (7.6B pretrained base, zero SFT) on MATH-500,
comparing two standard prompts (Qwen-Math boxed vs <think>/<answer>) and measuring 28-layer base_resid_rms.json.
"""

import gc
import json
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from environments.math_env import extract_model_answer, verify_math

MODEL_ID = "Qwen/Qwen2.5-7B"
OUT = "experiments/constant_nudge/results/qwen25_7b/probe"

PROMPTS_CFG = {
    "qwen_math": "Please reason step by step, and put your final answer within \\boxed{}.",
    "think_answer": (
        "You are a helpful assistant. You must always think step-by-step. Put "
        "your thinking process inside <think> and </think> tags, and put your final answer "
        "inside <answer> and </answer> tags."
    ),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(100))
    items = [{"idx": i, "question": x["problem"], "answer": x["answer"]} for i, x in enumerate(ds)]

    from vllm import LLM, SamplingParams
    llm = LLM(
        model=MODEL_ID, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.88, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999, stop=["<|im_end|>", "<|endoftext|>"])

    summary = {"model": MODEL_ID, "probes": {}}
    best_key, best_prompts, best_texts = None, None, None

    for key, sys_p in PROMPTS_CFG.items():
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": it["question"]}],
                tokenize=False, add_generation_prompt=True,
            )
            for it in items
        ]
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        acc = fmt_box = fmt_tag = cut = 0
        for it, t, o in zip(items, texts, outs):
            pred, has_tag = extract_model_answer(t)
            ok = verify_math(pred, it["answer"])
            acc += ok
            fmt_tag += has_tag
            fmt_box += ("\\boxed{" in t)
            cut += (o.outputs[0].finish_reason == "length")
        n = len(items)
        r = {
            "N": n,
            "acc": round(acc / n, 4),
            "boxed_rate": round(fmt_box / n, 4),
            "tag_rate": round(fmt_tag / n, 4),
            "cutoff_rate": round(cut / n, 4),
            "mean_chars": round(sum(len(t) for t in texts) / n, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        summary["probes"][key] = r
        print(f"[Qwen2.5-7B {key:13s}] acc={r['acc']:.3f} boxed={r['boxed_rate']:.2f} tag={r['tag_rate']:.2f} cut={r['cutoff_rate']:.2f} chars={r['mean_chars']:.0f} ({r['elapsed_s']}s)", flush=True)
        print(f"  Sample 0 (gold={items[0]['answer']}): {texts[0][:350]!r}", flush=True)
        if best_key is None or r["acc"] > summary["probes"][best_key]["acc"]:
            best_key, best_prompts, best_texts = key, prompts, texts

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\nMeasuring Qwen2.5-7B 28-layer base_resid_rms using '{best_key}' completions...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    dev = next(model.parameters()).device
    n_layers = len(model.model.layers)
    d_model = model.config.hidden_size
    cur = {"mask": None}
    sq = [0.0] * n_layers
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
        for p, t in zip(best_prompts[:20], best_texts[:20]):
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

    base_rms = [round((sq[l] / (ntok * d_model)) ** 0.5, 5) for l in range(n_layers)]
    with open(f"{OUT}/base_resid_rms.json", "w") as f:
        json.dump(base_rms, f, indent=2)
    summary["best_prompt"] = best_key
    summary["n_layers"] = n_layers
    summary["d_model"] = d_model
    summary["bias_params"] = n_layers * d_model
    summary["rms_preview"] = {"L0": base_rms[0], f"L{n_layers//2}": base_rms[n_layers//2], f"L{n_layers-1}": base_rms[-1], "ntok": ntok}
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE base_resid_rms ({n_layers}x{d_model}={n_layers*d_model} params): L0={base_rms[0]:.3f} L{n_layers//2}={base_rms[n_layers//2]:.3f} L{n_layers-1}={base_rms[-1]:.3f} (ntok={ntok})", flush=True)


if __name__ == "__main__":
    main()
