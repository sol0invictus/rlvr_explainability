"""Download/load HuggingFaceTB/SmolLM3-3B in vLLM, inspect its exact vLLM module structure,
and probe N=64 held-out prompts across 5 reasoning_gym tasks to pick the cleanest RLVR task.

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/smollm3/probe_smollm3.py
"""

import importlib.util
import json
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import reasoning_gym
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
OUT = "experiments/constant_nudge/results/smollm3/probe"

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)

TASKS = [
    ("leg_counting", {}, 1024),
    ("basic_arithmetic", {}, 1024),
    ("base_conversion", {}, 1024),
    ("syllogism", {}, 1024),
    ("countdown", {"min_numbers": 4, "max_numbers": 5, "min_target": 10, "max_target": 200}, 1536),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.75,
        seed=9999,
        enforce_eager=True,
        enable_prefix_caching=False,
        disable_log_stats=True,
    )

    # Inspect exact vLLM model structure so we know hook paths for Bias-RL & static interventions
    def _inspect(model):
        print("\n=== vLLM Model Structure ===", flush=True)
        print("root class:", type(model), flush=True)
        for name, mod in model.named_children():
            print(f"  child: {name} -> {type(mod).__name__}", flush=True)
        if hasattr(model, "model"):
            inner = model.model
            print("  inner:", type(inner).__name__, flush=True)
            if hasattr(inner, "layers"):
                print(f"  num layers: {len(inner.layers)}, layer0: {type(inner.layers[0]).__name__}", flush=True)
                for n, m in inner.layers[0].named_modules():
                    if n:
                        print(f"    layer0.{n}: {type(m).__name__}", flush=True)
            elif hasattr(inner, "model") and hasattr(inner.model, "layers"):
                print(f"  inner.model num layers: {len(inner.model.layers)}, layer0: {type(inner.model.layers[0]).__name__}", flush=True)
                for n, m in inner.model.layers[0].named_modules():
                    if n:
                        print(f"    layer0.{n}: {type(m).__name__}", flush=True)

    llm.apply_model(_inspect)

    summary = {}
    for task, params, max_tok in TASKS:
        ds = reasoning_gym.create_dataset(task, size=64, seed=9999, **params)
        items = list(ds)
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": elv.SYSTEM_PROMPT},
                 {"role": "user", "content": it["question"]}],
                tokenize=False, add_generation_prompt=True,
            )
            for it in items
        ]
        sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=max_tok, seed=9999)
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        cutoffs = sum(1 for o in outs if o.outputs[0].finish_reason == "length")
        res, samples = elv.score(task, ds, items, texts)
        res["mean_chars"] = round(sum(len(t) for t in texts) / len(texts), 1)
        res["cutoff_rate"] = round(cutoffs / len(texts), 4)
        res["elapsed_s"] = round(time.time() - t0, 1)
        summary[task] = res
        print(
            f"  {task:18s} | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  "
            f"fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  "
            f"chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)",
            flush=True,
        )
        print(f"    sample0: {texts[0].replace(chr(10), ' ')[:200]}", flush=True)

    with open(f"{OUT}/probe_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {OUT}/probe_summary.json", flush=True)


if __name__ == "__main__":
    main()
