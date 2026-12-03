"""Follow-up sanity controls for the static-vs-conditional RLVR pilot (100% zero-training).

Runs 8 targeted controls on N=100 held-out prompts (exact paper 2048-token protocol):
  countdown:
    1. rand_resid_steer       : norm-matched random 36-vector residual steer (null control for 0.830!)
    2. full_minus_resid_mean  : full countdown_r8 minus its 36 exact block residual means (necessity test!)
    3. r32_resid_steer_all    : 36 constant residual vectors from countdown_r32 (weight cos=0.000 with r8)
    4. full_r4                : collapsed countdown_r4 baseline on same N=100
    5. r4_cond_only           : countdown_r4 minus its module means (does debiasing rescue r4 collapse?)
    6. r4_minus_resid_mean    : countdown_r4 minus its 36 block residual means
  shortest_path:
    7. full_minus_resid_mean  : collapsed shortest_path_r8 minus its 36 block residual means
    8. resid_steer_all        : 36 constant residual vectors from shortest_path_r8 alone

Usage (repo root):
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/pilot_controls.py
"""

import importlib.util
import json
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import reasoning_gym
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

R = "experiments/countdown_lora/results"
OUT = "experiments/constant_nudge/results/geometry/pilot_static_cond"
BASE_MODEL = "outputs/sft_qwen3_4b"
L = 36

ADAPTERS = {
    "countdown_r8": f"{R}/sft_rank_sweep/r8",
    "countdown_r32": f"{R}/sft_r32/r32",
    "countdown_r4": f"{R}/sft_rank_sweep/r4",
    "shortest_path_r8": f"{R}/other_tasks/shortest_path/r8",
}

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("elv", os.path.join(HERE, "..", "..", "..", "countdown_lora", "rank_sweep", "eval_lora_vllm.py"))
elv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elv)


def main():
    t0 = time.time()
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    vecs = torch.load(f"{OUT}/static_vectors.pt", map_location="cpu", weights_only=False)

    # Pack module means for r4
    packed_bias = {}
    for an in ("countdown_r4", "countdown_r8", "shortest_path_r8"):
        bm = vecs["mod_mean"][an]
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

    # Norm-matched random 36 residual vectors matching countdown_r8|countdown per-layer norms
    gen = torch.Generator().manual_seed(12345)
    ref_rm = vecs["resid_mean"]["countdown_r8|countdown"]
    rand_rm = torch.randn(ref_rm.shape, generator=gen)
    rand_rm = rand_rm / rand_rm.norm(dim=-1, keepdim=True).clamp_min(1e-12) * ref_rm.norm(dim=-1, keepdim=True)
    vecs["resid_mean"]["rand_matched_cnt_r8"] = rand_rm

    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        max_model_len=2560,
        gpu_memory_utilization=0.8,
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
        if mode == "full":
            return

        def reg(m):
            dev = next(m.parameters()).device
            dt = next(m.parameters()).dtype
            if mode == "resid_steer":
                sign = c.get("sign", 1.0)
                rm = vecs["resid_mean"][c["resid_key"]]
                for l, layer in enumerate(m.model.layers):
                    v = (sign * rm[l]).to(device=dev, dtype=dt)
                    def mk_blk(v=v):
                        def h(mod, inp, out):
                            return (out[0] + v, out[1])
                        return h
                    hook_holder["handles"].append(layer.register_forward_hook(mk_blk()))
            elif mode == "cond_only":
                pb = packed_bias[c["bias_src"]]
                for l, layer in enumerate(m.model.layers):
                    for mod, b_cpu in [
                        (layer.self_attn.qkv_proj, pb[l]["qkv"]),
                        (layer.self_attn.o_proj, pb[l]["o"]),
                        (layer.mlp.gate_up_proj, pb[l]["gate_up"]),
                        (layer.mlp.down_proj, pb[l]["down"]),
                    ]:
                        b = (-b_cpu).to(device=dev, dtype=dt)
                        def mk_lin(b=b):
                            def h(mod, inp, out):
                                if isinstance(out, tuple):
                                    return (out[0] + b,) + out[1:]
                                return out + b
                            return h
                        hook_holder["handles"].append(mod.register_forward_hook(mk_lin()))

        llm.apply_model(reg)

    CONTROLS = {
        "countdown": [
            ("rand_resid_steer",      dict(mode="resid_steer", resid_key="rand_matched_cnt_r8", sign=1.0)),
            ("full_minus_resid_mean", dict(mode="resid_steer", adapter="countdown_r8", resid_key="countdown_r8|countdown", sign=-1.0)),
            ("r32_resid_steer_all",   dict(mode="resid_steer", resid_key="countdown_r32|countdown", sign=1.0)),
            ("full_r4",               dict(mode="full", adapter="countdown_r4")),
            ("r4_cond_only",          dict(mode="cond_only", adapter="countdown_r4", bias_src="countdown_r4")),
            ("r4_minus_resid_mean",   dict(mode="resid_steer", adapter="countdown_r4", resid_key="countdown_r4|countdown", sign=-1.0)),
        ],
        "shortest_path": [
            ("full_minus_resid_mean", dict(mode="resid_steer", adapter="shortest_path_r8", resid_key="shortest_path_r8|shortest_path", sign=-1.0)),
            ("resid_steer_all",       dict(mode="resid_steer", resid_key="shortest_path_r8|shortest_path", sign=1.0)),
        ],
    }

    lora_id_map = {an: idx + 1 for idx, an in enumerate(ADAPTERS.keys())}
    results = {}
    for task, specs in CONTROLS.items():
        ds = reasoning_gym.create_dataset(task, size=100, seed=9999, **elv.TASK_PARAMS.get(task, {}))
        items = list(ds)
        prompts = [
            [{"role": "system", "content": elv.SYSTEM_PROMPT},
             {"role": "user", "content": item["question"]}]
            for item in items
        ]
        sampling = SamplingParams(temperature=0.1, max_tokens=2048, seed=9999)
        print(f"\n=== CONTROLS: {task} (N=100) ===", flush=True)
        results[task] = {}
        for name, c in specs:
            cache_path = f"{OUT}/eval/{task}__{name}.json"
            if os.path.exists(cache_path):
                m = json.load(open(cache_path))["metrics"]
                results[task][name] = m
                print(f"  [cached] {name:24s} | acc={m['acc']:.3f}  strict={m['acc_strict']:.3f}  fmt={m['format_rate']:.2f}  cut={m['cutoff_rate']:.2f}  chars={m['mean_chars']:.0f}", flush=True)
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
            results[task][name] = metrics
            print(f"  {name:24s} | acc={metrics['acc']:.3f}  strict={metrics['acc_strict']:.3f}  "
                  f"fmt={metrics['format_rate']:.2f}  cut={metrics['cutoff_rate']:.2f}  "
                  f"chars={metrics['mean_chars']:.0f}  ({metrics['elapsed_s']:.0f}s)", flush=True)

    llm.apply_model(clear_hooks)
    with open(f"{OUT}/controls_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone controls in {(time.time()-t0)/60:.1f} min -> {OUT}/controls_summary.json")


if __name__ == "__main__":
    main()
