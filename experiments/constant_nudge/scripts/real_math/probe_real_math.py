"""Probe real math benchmarks (GSM8K + Hendrycks MATH Levels 1-4 / MATH-500) on Qwen3-4B
(outputs/sft_qwen3_4b) to find the cleanest real-world benchmark with strong RLVR headroom,
high base <answer> format compliance, and low truncation rate.

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/real_math/probe_real_math.py
"""

import json
import os
import re
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from datasets import load_dataset
from math_verify import ExprExtractionConfig, LatexExtractionConfig, StringExtractionConfig, parse, verify
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

BASE_MODEL = "outputs/sft_qwen3_4b"
OUT = "experiments/constant_nudge/results/real_math/probe"
SYS_PROMPT = (
    "You are a helpful assistant. You must always think step-by-step. Put "
    "your thinking process inside <think> and </think> tags, and put your final answer "
    "inside <answer> and </answer> tags."
)


def check_math_answer(resp, gold):
    m = re.search(r"<answer>(.*?)</answer>", resp, re.DOTALL)
    has_tag = m is not None
    ext = m.group(1).strip() if has_tag else None
    if not ext:
        # fallback: last \boxed{...}
        bm = re.findall(r"\\boxed\{([^}]+)\}", resp)
        ext = bm[-1].strip() if bm else None
    if not ext:
        return False, False, has_tag
    cfgs = [LatexExtractionConfig(), ExprExtractionConfig(), StringExtractionConfig()]
    try:
        gp = parse(str(gold), extraction_mode="first_match", extraction_config=cfgs)
        ap = parse(ext, extraction_mode="first_match", extraction_config=cfgs)
        ok = bool(verify(ap, gp)) if len(gp) > 0 else (ext.strip() == str(gold).strip())
    except Exception:
        ok = ext.strip() == str(gold).strip()
    return ok, (ok and has_tag), has_tag


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.75, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )

    # 1. GSM8K test (N=100)
    gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(100))
    gsm_items = [(x["question"], x["answer"].split("####")[-1].strip()) for x in gsm]

    # 2. MATH-500 (N=100, and split by level 1-3 vs 4-5)
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m_l13 = [(x["problem"], x["answer"]) for x in m500 if x.get("level", 3) <= 3][:100]
    m_all = [(x["problem"], x["answer"]) for x in m500][:100]

    summary = {}
    for name, items, max_tok in [
        ("gsm8k_100", gsm_items, 1024),
        ("math500_all_100", m_all, 1536),
        ("math500_L1to3_100", m_l13, 1536),
    ]:
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": q}],
                tokenize=False, add_generation_prompt=True,
            )
            for q, _ in items
        ]
        sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=max_tok, seed=9999)
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        cut = sum(1 for o in outs if o.outputs[0].finish_reason == "length") / len(texts)
        acc, strict, fmt = 0, 0, 0
        for t, (_, g) in zip(texts, items):
            ok, oks, tag = check_math_answer(t, g)
            acc += ok
            strict += oks
            fmt += tag
        n = len(items)
        mc = sum(len(t) for t in texts) / n
        summary[name] = {
            "n": n, "acc": round(acc / n, 3), "strict": round(strict / n, 3),
            "fmt": round(fmt / n, 3), "cut": round(cut, 3), "chars": round(mc, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        r = summary[name]
        print(f"  {name:20s} | acc={r['acc']:.3f}  strict={r['strict']:.3f}  fmt={r['fmt']:.2f}  cut={r['cut']:.2f}  chars={r['chars']:.0f}  ({r['elapsed_s']}s)", flush=True)
        print("    ex0:", texts[0].replace("\n", " ")[:200], flush=True)

    json.dump(summary, open(f"{OUT}/probe_summary.json", "w"), indent=2)
    print(f"Saved -> {OUT}/probe_summary.json", flush=True)


if __name__ == "__main__":
    main()
