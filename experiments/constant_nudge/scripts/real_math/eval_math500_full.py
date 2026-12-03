"""Full MATH-500 (N=500) evaluation across Base, LoRA r=8, extracted static add/subtract, and 92K Bias-Only GRPO.

Saves per-problem predictions + paired McNemar exact two-sided p-values to
experiments/constant_nudge/results/real_math/math500_full/.
"""

import json
import math
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot_math as pm

OUT = "experiments/constant_nudge/results/real_math/math500_full"
VEC_PATH = "experiments/constant_nudge/results/real_math/pilot_math500/static_vectors.pt"
BIAS_PATH = "experiments/constant_nudge/results/real_math/math_bias_rl/checkpoint-150/bias_vectors.pt"
LORA_CKPT = "experiments/constant_nudge/results/real_math/math_r8/checkpoint-150"


def mcnemar_exact(rows_a, rows_b):
    """Exact two-sided binomial McNemar test on paired binary correctness."""
    n10 = sum(1 for a, b in zip(rows_a, rows_b) if (not a["correct"]) and b["correct"])  # a wrong -> b right
    n01 = sum(1 for a, b in zip(rows_a, rows_b) if a["correct"] and (not b["correct"]))  # a right -> b wrong
    n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "p_exact": 1.0}
    k = min(n10, n01)
    # exact two-sided binomial tail 2 * sum_{i=0}^k C(n,i) 0.5^n
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"n10": n10, "n01": n01, "p_exact": min(1.0, p)}


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(pm.BASE_MODEL)
    items, prompts = pm.load_math500(tok, n=500)
    print(f"Loaded full MATH-500: N={len(items)}", flush=True)

    sv = torch.load(VEC_PATH, map_location="cpu", weights_only=False)
    resid_mean = sv["resid_mean"]
    mod_mean = sv["mod_mean"]
    bv = torch.load(BIAS_PATH, map_location="cpu", weights_only=False)["resid_mean"]

    gen_cpu = torch.Generator().manual_seed(0)
    rand_resid = {}
    for l in range(pm.L):
        r = torch.randn(resid_mean[l].shape, generator=gen_cpu)
        r *= resid_mean[l].norm() / (r.norm() + 1e-12)
        rand_resid[l] = r

    from vllm import LLM
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=pm.BASE_MODEL,
        dtype="bfloat16",
        max_model_len=2560,
        gpu_memory_utilization=0.78,
        seed=9999,
        enable_lora=True,
        max_lora_rank=16,
        enforce_eager=True,
        enable_prefix_caching=False,
        disable_log_stats=True,
    )
    lora_req = LoRARequest("math_r8_s150", 1, LORA_CKPT)

    plan = [
        ("base", None, None, 1.0, 1.0, None),
        ("rand_resid_steer", "resid", rand_resid, 1.0, 1.0, None),
        ("resid_steer_all", "resid", resid_mean, 1.0, 1.0, None),
        ("resid_steer_1.5", "resid", resid_mean, 1.5, 1.0, None),
        ("static_mod_bias", "mod_bias", mod_mean, 1.0, 1.0, None),
        ("bias_rl_step150", "resid", bv, 1.0, 1.0, None),
        ("full_lora_step150", None, None, 1.0, 1.0, lora_req),
        ("full_minus_resid_mean", "resid", resid_mean, 1.0, -1.0, lora_req),
        ("cond_only", "mod_bias", mod_mean, 1.0, -1.0, lora_req),
    ]

    summary = {"N": 500, "conditions": {}, "mcnemar_vs_base": {}, "mcnemar_vs_full": {}, "mcnemar_parity": {}}
    all_rows = {}
    t_all = time.time()

    for name, kind, vecs, sc, sign, lreq in plan:
        cache_p = f"{OUT}/{name}.json"
        if os.path.exists(cache_p):
            with open(cache_p) as f:
                d = json.load(f)
            res = {k: v for k, v in d.items() if k != "rows"}
            rows = d["rows"]
            print(f"  [CACHED] {name:24s} acc={res['acc']:.4f} strict={res['acc_strict']:.4f} fmt={res['format_rate']:.3f} cut={res['cutoff_rate']:.3f} chars={res['mean_chars']:.0f}", flush=True)
        else:
            pm.install_vllm_hooks(llm, kind, vecs, scale=sc, sign=sign)
            res, rows = pm.run_vllm_eval(llm, items, prompts, max_tokens=1536, lora_req=lreq)
            with open(cache_p, "w") as f:
                json.dump({**res, "rows": rows}, f)
            print(f"  {name:24s} acc={res['acc']:.4f} strict={res['acc_strict']:.4f} fmt={res['format_rate']:.3f} cut={res['cutoff_rate']:.3f} chars={res['mean_chars']:.0f} ({res['elapsed_s']}s)", flush=True)
        summary["conditions"][name] = res
        all_rows[name] = rows

    # Paired McNemar tests
    for name in summary["conditions"]:
        if name != "base":
            summary["mcnemar_vs_base"][name] = mcnemar_exact(all_rows["base"], all_rows[name])
        if name != "full_lora_step150":
            summary["mcnemar_vs_full"][name] = mcnemar_exact(all_rows["full_lora_step150"], all_rows[name])

    for a, b in [
        ("resid_steer_all", "bias_rl_step150"),
        ("static_mod_bias", "bias_rl_step150"),
        ("bias_rl_step150", "full_lora_step150"),
        ("full_lora_step150", "full_minus_resid_mean"),
    ]:
        summary["mcnemar_parity"][f"{a}__vs__{b}"] = mcnemar_exact(all_rows[a], all_rows[b])

    summary["total_elapsed_s"] = round(time.time() - t_all, 1)
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== PAIRED MCNEMAR SUMMARY (N=500) ===", flush=True)
    for k, v in summary["mcnemar_vs_base"].items():
        print(f"  base -> {k:24s}: +{v['n10']}/-{v['n01']}  p={v['p_exact']:.3e}", flush=True)
    for k, v in summary["mcnemar_parity"].items():
        print(f"  {k:44s}: +{v['n10']}/-{v['n01']}  p={v['p_exact']:.3e}", flush=True)
    print(f"DONE in {summary['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
