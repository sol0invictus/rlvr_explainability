"""Evaluate Bias-Only GRPO checkpoints (bias_vectors.pt) on held-out prompts via vLLM
and measure cosine alignment against extracted LoRA / Full-FT static residual shifts.

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/bias_rl/eval_bias_vllm.py \
      --run_dir experiments/constant_nudge/results/bias_rl/leg_counting \
      --task leg_counting --n 200 --max_tokens 1024
"""

import argparse
import glob
import importlib.util
import json
import os
import re
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import reasoning_gym
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

BASE_MODEL = "outputs/sft_qwen3_4b"
L = 36

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)


def cos_vec(a, b):
    na, nb = a.norm().item(), b.norm().item()
    return 0.0 if na < 1e-12 or nb < 1e-12 else float((a @ b).item() / (na * nb))


def set_vllm_resid_hooks(llm, vecs):
    def _setup(model):
        if hasattr(model, "_bias_handles"):
            for h in model._bias_handles:
                h.remove()
        model._bias_handles = []
        if vecs is None:
            return
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        for l, layer in enumerate(model.model.layers):
            v = vecs[l].to(dev, dtype=dtype)
            def mk(v=v):
                def h(mod, inp, out):
                    if torch.is_tensor(out):
                        return out + v
                    return (out[0] + v,) + out[1:]
                return h
            model._bias_handles.append(layer.register_forward_hook(mk()))
    llm.apply_model(_setup)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--base_model", default=BASE_MODEL)
    p.add_argument("--system_prompt", default=None)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--task_params", type=str, default="{}")
    p.add_argument("--ref_vecs_pt", type=str, default=None, help="Optional static_vectors.pt for cosine comparison")
    p.add_argument("--ref_key", type=str, default=None, help="Key path inside ref_vecs_pt (e.g. step150|resid_mean)")
    args = p.parse_args()

    sys_prompt = args.system_prompt if args.system_prompt is not None else elv.SYSTEM_PROMPT
    task_params = json.loads(args.task_params)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    ds = reasoning_gym.create_dataset(args.task, size=args.n, seed=9999, **task_params)
    items = list(ds)
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt},
             {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        for it in items
    ]

    # Collect checkpoints + final
    ckpts = []
    for d in glob.glob(os.path.join(args.run_dir, "checkpoint-*")):
        m = re.search(r"checkpoint-(\d+)$", d)
        pt = os.path.join(d, "bias_vectors.pt")
        if m and os.path.exists(pt):
            ckpts.append((int(m.group(1)), f"step{m.group(1)}", pt))
    ckpts.sort()
    final_pt = os.path.join(args.run_dir, "bias_vectors.pt")
    if os.path.exists(final_pt):
        ckpts.append((10**9, "final", final_pt))

    ref_vecs = None
    if args.ref_vecs_pt and os.path.exists(args.ref_vecs_pt):
        d = torch.load(args.ref_vecs_pt, map_location="cpu")
        if args.ref_key:
            for k in args.ref_key.split("|"):
                d = d[k]
        ref_vecs = d

    max_model_len = max(1536, args.max_tokens + 512)
    llm = LLM(
        model=args.base_model, dtype="bfloat16", max_model_len=max_model_len,
        gpu_memory_utilization=0.75, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=args.max_tokens, seed=9999)

    out_dir = os.path.join(args.run_dir, "eval")
    os.makedirs(out_dir, exist_ok=True)
    summary = {}

    # Base + each checkpoint
    for name, pt in [("base", None)] + [(n, path) for _, n, path in ckpts]:
        vecs = None if pt is None else torch.load(pt, map_location="cpu")["resid_mean"]
        set_vllm_resid_hooks(llm, vecs)
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        cutoffs = sum(1 for o in outs if o.outputs[0].finish_reason == "length")
        res, samples = elv.score(args.task, ds, items, texts)
        res["mean_chars"] = round(sum(len(t) for t in texts) / len(texts), 1)
        res["cutoff_rate"] = round(cutoffs / len(texts), 4)
        res["elapsed_s"] = round(time.time() - t0, 1)

        if vecs is not None:
            norms = [vecs[l].norm().item() for l in range(L)]
            res["mean_bias_norm"] = round(sum(norms) / L, 4)
            res["bias_norm_by_q"] = {f"q{q}": round(sum(norms[q*9:(q+1)*9])/9, 4) for q in range(4)}
            if ref_vecs is not None:
                cs = [cos_vec(vecs[l], ref_vecs[l]) for l in range(L)]
                res["cos_vs_ref"] = {
                    "mean": round(sum(cs) / L, 4),
                    "by_q": {f"q{q}": round(sum(cs[q*9:(q+1)*9])/9, 4) for q in range(4)},
                }

        summary[name] = res
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump({"metrics": res, "samples": samples}, f, indent=2)
        cos_str = f"  cos_ref={res['cos_vs_ref']['mean']:+.3f} (q3={res['cos_vs_ref']['by_q']['q3']:+.3f})" if "cos_vs_ref" in res else ""
        print(
            f"  {name:10s} | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  "
            f"fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  "
            f"chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s){cos_str}",
            flush=True,
        )

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
