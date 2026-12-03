"""Clean Constant-Nudge test on leg_counting (r=8 LoRA, length_penalty=False, 100% base format).

Step 1: Score base + checkpoints (50, 100, 150, 200, 250) on N=200 held-out prompts (vLLM).
Step 2: Extract module means z_bar and exact block residual deltas d_bar on the best (and final, if
        different) checkpoint; compute R^2_const vs norm-matched random control + cross-task cosine.
Step 3: Causal generation evals on N=200 held-out prompts:
        base, full, rand_resid_steer, resid_steer_all, resid_steer_q1,
        resid_steer_0.5, resid_steer_1.5, static_mod_bias, cond_only,
        full_minus_resid_mean, cross_cnt_resid_steer.

Usage (repo root):
  .venv-vllm/bin/python experiments/constant_nudge/scripts/geometry/pilot_leg_counting.py
"""

import importlib.util
import json
import os
import sys
import time
from collections import defaultdict

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import reasoning_gym
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

BASE_MODEL = "outputs/sft_qwen3_4b"
RUN_DIR = "experiments/constant_nudge/results/leg_counting_clean/r8"
OUT = "experiments/constant_nudge/results/geometry/pilot_leg_counting"
PRIOR_VECS = "experiments/constant_nudge/results/geometry/pilot_static_cond/static_vectors.pt"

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


def load_lora_gpu(path, dev):
    cfg = json.load(open(f"{path}/adapter_config.json"))
    s = cfg["lora_alpha"] / cfg["r"]
    out = {}
    with safe_open(f"{path}/adapter_model.safetensors", "pt") as f:
        for l in range(L):
            for m in MODS:
                st = f"base_model.model.model.layers.{l}.{m}"
                A = f.get_tensor(st + ".lora_A.weight").float().to(dev)
                B = f.get_tensor(st + ".lora_B.weight").float().to(dev) * s
                out[(l, m)] = (A, B)
    return out


def extract_vectors(ckpt_path, ckpt_name, samples_json, n_extract=48, max_resp=512):
    t0 = time.time()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(dev).eval()

    ad = load_lora_gpu(ckpt_path, dev)
    # Norm-matched random rank-8 control
    gen = torch.Generator(device=dev).manual_seed(0)
    rand_ad = {}
    for k, (A, B) in ad.items():
        Ar = torch.randn(A.shape, generator=gen, device=dev)
        Br = torch.randn(B.shape, generator=gen, device=dev)
        Br *= torch.linalg.norm(B @ A) / torch.linalg.norm(Br @ Ar)
        rand_ad[k] = (Ar, Br)

    lin = {}
    for l, layer in enumerate(model.model.layers):
        for m in MODS:
            sub = layer
            for part in m.split("."):
                sub = getattr(sub, part)
            lin[(l, m)] = sub

    ds = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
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

    # --- A1: module-level R^2_const ---
    mod_sum = {"learned": {}, "random": {}}
    mod_sq = {"learned": defaultdict(float), "random": defaultdict(float)}
    cur = {"mask": None}
    handles = []
    for (l, m), sub in lin.items():
        def mk(l=l, m=m):
            def h(mod, inp, out):
                x = inp[0][0][cur["mask"]].float()
                for tag, fac in (("learned", ad), ("random", rand_ad)):
                    A, B = fac[(l, m)]
                    z = (x @ A.T) @ B.T
                    s = z.sum(dim=0).double()
                    mod_sum[tag][(l, m)] = s if (l, m) not in mod_sum[tag] else mod_sum[tag][(l, m)] + s
                    mod_sq[tag][(l, m)] += z.pow(2).sum().item()
            return h
        handles.append(sub.register_forward_hook(mk()))

    ntok = 0
    for pi, ri in seqs:
        ids = torch.tensor([pi + ri], device=dev)
        mask = torch.zeros(ids.shape[1], dtype=torch.bool, device=dev)
        mask[len(pi):] = True
        cur["mask"] = mask
        with torch.no_grad():
            model(ids)
        ntok += int(mask.sum())
    for h in handles:
        h.remove()

    mod_mean = {}
    mod_r2 = {}
    for tag in ("learned", "random"):
        tot_m, tot_e = 0.0, 0.0
        by_q = defaultdict(list)
        for l in range(L):
            for m in MODS:
                mu = (mod_sum[tag][(l, m)] / ntok).float()
                if tag == "learned":
                    mod_mean[(l, m)] = mu.cpu()
                msq = mu.pow(2).sum().item()
                esq = mod_sq[tag][(l, m)] / ntok
                by_q[l // 9].append(msq / max(esq, 1e-12))
                tot_m += msq
                tot_e += esq
        mod_r2[tag] = {
            "overall": round(tot_m / max(tot_e, 1e-12), 4),
            "by_q": {f"q{q}": round(sum(v) / len(v), 4) for q, v in by_q.items()},
        }

    # --- A2: exact block residual deltas ---
    active = {"fac": None}
    lora_h = []
    for (l, m), sub in lin.items():
        def mk_add(l=l, m=m):
            def h(mod, inp, out):
                if active["fac"] is None:
                    return out
                A, B = active["fac"][(l, m)]
                return out + ((inp[0].float() @ A.T) @ B.T).to(out.dtype)
            return h
        lora_h.append(sub.register_forward_hook(mk_add()))

    block_inc = {}
    blk_h = []
    for l, layer in enumerate(model.model.layers):
        def mk_bh(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                block_inc[l] = (h_out - h_in)[cur["mask"]].float()
            return h
        blk_h.append(layer.register_forward_hook(mk_bh()))

    d_sum = {tag: [torch.zeros(model.config.hidden_size, device=dev, dtype=torch.float64) for _ in range(L)]
             for tag in ("learned", "random")}
    d_sq = {tag: [0.0 for _ in range(L)] for tag in ("learned", "random")}
    for pi, ri in seqs:
        ids = torch.tensor([pi + ri], device=dev)
        mask = torch.zeros(ids.shape[1], dtype=torch.bool, device=dev)
        mask[len(pi):] = True
        cur["mask"] = mask
        with torch.no_grad():
            active["fac"] = None
            model(ids)
            base_inc = {l: block_inc[l].clone() for l in range(L)}
            for tag, fac in (("learned", ad), ("random", rand_ad)):
                active["fac"] = fac
                model(ids)
                for l in range(L):
                    delta = block_inc[l] - base_inc[l]
                    d_sum[tag][l] += delta.sum(dim=0).double()
                    d_sq[tag][l] += delta.pow(2).sum().item()
            active["fac"] = None
    for h in lora_h + blk_h:
        h.remove()

    resid_mean = {}
    resid_r2 = {}
    for tag in ("learned", "random"):
        mu_mat = torch.stack([(d_sum[tag][l] / ntok).float() for l in range(L)], dim=0)
        resid_mean[tag] = mu_mat.cpu()
        r2_l = []
        tot_m, tot_e = 0.0, 0.0
        for l in range(L):
            msq = mu_mat[l].pow(2).sum().item()
            esq = d_sq[tag][l] / ntok
            r2_l.append(msq / max(esq, 1e-12))
            tot_m += msq
            tot_e += esq
        resid_r2[tag] = {
            "overall": round(tot_m / max(tot_e, 1e-12), 4),
            "by_q": {f"q{q}": round(sum(r2_l[9*q:9*(q+1)]) / 9, 4) for q in range(4)},
        }

    # Cross-task residual cosine against prior adapters
    cross_cos = {}
    if os.path.exists(PRIOR_VECS):
        pv = torch.load(PRIOR_VECS, map_location="cpu", weights_only=False)["resid_mean"]
        for k in ("countdown_r8|countdown", "syllogism_r8|syllogism", "shortest_path_r8|shortest_path"):
            if k in pv:
                cs = [cos_vec(resid_mean["learned"][l], pv[k][l]) for l in range(L)]
                cross_cos[k] = {
                    "mean": round(sum(cs) / L, 4),
                    "by_q": {f"q{q}": round(sum(cs[9*q:9*(q+1)]) / 9, 4) for q in range(4)},
                }

    del model, ad, rand_ad
    torch.cuda.empty_cache()
    print(f"[extract {ckpt_name}] {ntok} tokens in {time.time()-t0:.1f}s | "
          f"mod R^2={mod_r2['learned']['overall']} (rand {mod_r2['random']['overall']}) | "
          f"resid R^2={resid_r2['learned']['overall']} (rand {resid_r2['random']['overall']})", flush=True)
    return {
        "ckpt_name": ckpt_name,
        "ckpt_path": ckpt_path,
        "ntok": ntok,
        "mod_r2": mod_r2,
        "resid_r2": resid_r2,
        "cross_cos": cross_cos,
    }, mod_mean, resid_mean["learned"]


def main():
    t0 = time.time()
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    ds = reasoning_gym.create_dataset("leg_counting", size=200, seed=9999)
    items = list(ds)
    prompts = [
        [{"role": "system", "content": elv.SYSTEM_PROMPT},
         {"role": "user", "content": it["question"]}]
        for it in items
    ]
    sampling = SamplingParams(temperature=0.1, max_tokens=1024, seed=9999)

    # --- Step 1: Score base + all checkpoints on N=200 ---
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False,
        enable_lora=True, max_lora_rank=16, max_loras=1, seed=9999,
    )

    ckpts = [("base", None)]
    for step in (50, 100, 150, 200, 250):
        p = f"{RUN_DIR}/checkpoint-{step}"
        if os.path.exists(f"{p}/adapter_model.safetensors"):
            ckpts.append((f"step{step}", p))
    if os.path.exists(f"{RUN_DIR}/adapter_model.safetensors") and not any(n == "step250" for n, _ in ckpts):
        ckpts.append(("final", RUN_DIR))

    print("\n=== STEP 1: leg_counting checkpoint curve (N=200) ===", flush=True)
    curve = {}
    for idx, (name, path) in enumerate(ckpts, start=1):
        cpath = f"{OUT}/eval/ckpt_{name}.json"
        if os.path.exists(cpath):
            m = json.load(open(cpath))["metrics"]
        else:
            ts = time.time()
            lora = LoRARequest(name, idx, path) if path else None
            outs = llm.chat(prompts, sampling, lora_request=lora, use_tqdm=False)
            resps = [o.outputs[0].text for o in outs]
            m, rows = elv.score("leg_counting", ds, items, resps)
            m["mean_chars"] = sum(len(r["response"]) for r in rows) / len(rows)
            m["cutoff_rate"] = sum("</think>" not in r["response"] for r in rows) / len(rows)
            m["elapsed_s"] = round(time.time() - ts, 1)
            json.dump({"metrics": m, "samples": rows}, open(cpath, "w"), indent=1)
        curve[name] = m
        print(f"  {name:10s} | acc={m['acc']:.3f}  strict={m['acc_strict']:.3f}  fmt={m['format_rate']:.2f}  cut={m['cutoff_rate']:.2f}  chars={m['mean_chars']:.0f}", flush=True)

    # Pick best checkpoint by strict acc (and also note final checkpoint if it collapsed!)
    trained = [(n, p) for n, p in ckpts if p is not None]
    best_name, best_path = max(trained, key=lambda np_: curve[np_[0]]["acc_strict"])
    final_name, final_path = trained[-1]
    targets = [(best_name, best_path)]
    if final_name != best_name and curve[best_name]["acc_strict"] - curve[final_name]["acc_strict"] >= 0.05:
        targets.append((final_name, final_path))
    print(f"\nSelected target checkpoint(s) for Constant Nudge test: {[t[0] for t in targets]}", flush=True)

    # Release vLLM temporarily to run clean HF extraction in Step 2 (so GPU has full 24GB free)
    del llm
    torch.cuda.empty_cache()

    # --- Step 2: Extract static vectors ---
    ext_summaries = {}
    ext_data = {}
    for cname, cpath in targets:
        summ, mod_mean, resid_mean = extract_vectors(cpath, cname, f"{OUT}/eval/ckpt_{cname}.json")
        ext_summaries[cname] = summ
        ext_data[cname] = (cpath, mod_mean, resid_mean)

    torch.save({k: {"mod_mean": v[1], "resid_mean": v[2]} for k, v in ext_data.items()}, f"{OUT}/static_vectors.pt")
    json.dump({"curve": curve, "extract": ext_summaries}, open(f"{OUT}/extract_summary.json", "w"), indent=2)

    # --- Step 3: Causal generation evals on N=200 via vLLM ---
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=1536,
        gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False,
        enable_lora=True, max_lora_rank=16, max_loras=1, seed=9999,
    )
    hook_holder = {"handles": []}

    def clear_hooks(m):
        for h in hook_holder["handles"]:
            h.remove()
        hook_holder["handles"] = []

    prior_cnt_resid = None
    if os.path.exists(PRIOR_VECS):
        prior_cnt_resid = torch.load(PRIOR_VECS, map_location="cpu", weights_only=False)["resid_mean"].get("countdown_r8|countdown")

    causal_all = {}
    lora_id = 10
    for cname, (cpath, mod_mean, resid_mean) in ext_data.items():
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

        specs = [
            ("rand_resid_steer",      dict(mode="resid", use_lora=False, rvec=rand_rm, scale=1.0)),
            ("resid_steer_all",       dict(mode="resid", use_lora=False, rvec=resid_mean, scale=1.0)),
            ("resid_steer_0.5",       dict(mode="resid", use_lora=False, rvec=resid_mean, scale=0.5)),
            ("resid_steer_1.5",       dict(mode="resid", use_lora=False, rvec=resid_mean, scale=1.5)),
            ("resid_steer_q1",        dict(mode="resid", use_lora=False, rvec=resid_mean, scale=1.0, layers=set(range(9, 18)))),
            ("static_mod_bias",       dict(mode="mod_bias", use_lora=False, sign=1.0, scale=1.0)),
            ("cond_only",             dict(mode="mod_bias", use_lora=True,  sign=-1.0, scale=1.0)),
            ("full_minus_resid_mean", dict(mode="resid", use_lora=True,  sign=-1.0, scale=1.0, rvec=resid_mean)),
        ]
        if prior_cnt_resid is not None:
            specs.append(("cross_cnt_resid_steer", dict(mode="resid", use_lora=False, rvec=prior_cnt_resid, scale=1.0)))

        print(f"\n=== STEP 3: Causal Constant-Nudge Evals on leg_counting ({cname}, N=200) ===", flush=True)
        print(f"  {'base (ref)':24s} | acc={curve['base']['acc']:.3f}  strict={curve['base']['acc_strict']:.3f}  fmt={curve['base']['format_rate']:.2f}  chars={curve['base']['mean_chars']:.0f}")
        print(f"  {'full (ref)':24s} | acc={curve[cname]['acc']:.3f}  strict={curve[cname]['acc_strict']:.3f}  fmt={curve[cname]['format_rate']:.2f}  chars={curve[cname]['mean_chars']:.0f}")
        causal_all[cname] = {"base": curve["base"], "full": curve[cname]}
        lora_id += 1
        lora_req_obj = LoRARequest(f"leg_{cname}", lora_id, cpath)
        for sname, sp in specs:
            ts = time.time()
            install(sp["mode"], sign=sp.get("sign", 1.0), scale=sp.get("scale", 1.0),
                    layers=sp.get("layers", None), rvec=sp.get("rvec", resid_mean))
            outs = llm.chat(prompts, sampling, lora_request=(lora_req_obj if sp["use_lora"] else None), use_tqdm=False)
            resps = [o.outputs[0].text for o in outs]
            m, rows = elv.score("leg_counting", ds, items, resps)
            m["mean_chars"] = sum(len(r["response"]) for r in rows) / len(rows)
            m["cutoff_rate"] = sum("</think>" not in r["response"] for r in rows) / len(rows)
            m["elapsed_s"] = round(time.time() - ts, 1)
            json.dump({"metrics": m, "samples": rows}, open(f"{OUT}/eval/{cname}__{sname}.json", "w"), indent=1)
            causal_all[cname][sname] = m
            print(f"  {sname:24s} | acc={m['acc']:.3f}  strict={m['acc_strict']:.3f}  fmt={m['format_rate']:.2f}  cut={m['cutoff_rate']:.2f}  chars={m['mean_chars']:.0f}  ({m['elapsed_s']:.0f}s)", flush=True)

    llm.apply_model(clear_hooks)
    json.dump({"curve": curve, "extract": ext_summaries, "causal": causal_all}, open(f"{OUT}/summary.json", "w"), indent=2)
    print(f"\nALL DONE in {(time.time()-t0)/60:.1f} min -> {OUT}/summary.json")


if __name__ == "__main__":
    main()
