"""Constant Nudge extraction + causal interventions + Bias-Only GRPO eval on canonical MATH-500 (N=200).

Usage:
  1) After math_r8 training:
     .venv-vllm/bin/python experiments/constant_nudge/scripts/real_math/pilot_math.py --mode lora
  2) After math_bias_rl training:
     .venv-vllm/bin/python experiments/constant_nudge/scripts/real_math/pilot_math.py --mode bias_rl
"""

import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from environments.math_env import extract_model_answer, verify_math

BASE_MODEL = "outputs/sft_qwen3_4b"
LORA_DIR = "experiments/constant_nudge/results/real_math/math_r8"
BIAS_DIR = "experiments/constant_nudge/results/real_math/math_bias_rl"
OUT = "experiments/constant_nudge/results/real_math/pilot_math500"
SYS_PROMPT = (
    "You are a helpful assistant. You must always think step-by-step. Put "
    "your thinking process inside <think> and </think> tags, and put your final answer "
    "inside <answer> and </answer> tags."
)
MODS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
L = 36


def cos_vec(a, b):
    na, nb = a.norm().item(), b.norm().item()
    return 0.0 if na < 1e-12 or nb < 1e-12 else float((a @ b).item() / (na * nb))


def load_math500(tok, n=200):
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(n))
    items = [{"idx": i, "question": x["problem"], "answer": x["answer"], "level": x.get("level", 0), "subject": x.get("subject", "")}
             for i, x in enumerate(ds)]
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": it["question"]}],
            tokenize=False, add_generation_prompt=True,
        )
        for it in items
    ]
    return items, prompts


def score_math(items, texts, outs):
    rows, acc, strict, fmt, cut = [], 0, 0, 0, 0
    for it, t, o in zip(items, texts, outs):
        pred, has_tag = extract_model_answer(t)
        ok = verify_math(pred, it["answer"])
        oks = ok and has_tag
        is_cut = (o.outputs[0].finish_reason == "length")
        acc += ok
        strict += oks
        fmt += has_tag
        cut += is_cut
        rows.append({"idx": it["idx"], "correct": ok, "correct_strict": oks, "extracted": pred, "gold": it["answer"], "response": t})
    n = len(items)
    return {
        "acc": round(acc / n, 4),
        "acc_strict": round(strict / n, 4),
        "format_rate": round(fmt / n, 4),
        "cutoff_rate": round(cut / n, 4),
        "mean_chars": round(sum(len(t) for t in texts) / n, 1),
        "num_samples": n,
    }, rows


def run_vllm_eval(llm, items, prompts, max_tokens=1536, lora_req=None):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=max_tokens, seed=9999)
    t0 = time.time()
    outs = llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    res, rows = score_math(items, texts, outs)
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res, rows


def install_vllm_hooks(llm, kind, vecs, scale=1.0, layers_subset=None, sign=1.0):
    def _setup(model):
        if hasattr(model, "_cn_handles"):
            for h in model._cn_handles:
                h.remove()
        model._cn_handles = []
        if kind is None:
            return
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        ls = set(range(L)) if layers_subset is None else set(layers_subset)

        if kind == "resid":
            for l in ls:
                v = (vecs[l] * (sign * scale)).to(dev, dtype=dtype)
                def mk(v=v):
                    def h(mod, inp, out):
                        if torch.is_tensor(out):
                            return out + v
                        return (out[0] + v,) + out[1:]
                    return h
                model._cn_handles.append(model.model.layers[l].register_forward_hook(mk()))
        elif kind == "mod_bias":
            for l in ls:
                layer = model.model.layers[l]
                qkv_b = torch.cat([
                    vecs[(l, "self_attn.q_proj")], vecs[(l, "self_attn.k_proj")], vecs[(l, "self_attn.v_proj")]
                ], dim=0).mul(sign * scale).to(dev, dtype=dtype)
                o_b = vecs[(l, "self_attn.o_proj")].mul(sign * scale).to(dev, dtype=dtype)
                gu_b = torch.cat([
                    vecs[(l, "mlp.gate_proj")], vecs[(l, "mlp.up_proj")]
                ], dim=0).mul(sign * scale).to(dev, dtype=dtype)
                d_b = vecs[(l, "mlp.down_proj")].mul(sign * scale).to(dev, dtype=dtype)

                def mk_b(b):
                    def h(mod, inp, out):
                        if torch.is_tensor(out):
                            return out + b
                        return (out[0] + b,) + out[1:]
                    return h

                model._cn_handles.append(layer.self_attn.qkv_proj.register_forward_hook(mk_b(qkv_b)))
                model._cn_handles.append(layer.self_attn.o_proj.register_forward_hook(mk_b(o_b)))
                model._cn_handles.append(layer.mlp.gate_up_proj.register_forward_hook(mk_b(gu_b)))
                model._cn_handles.append(layer.mlp.down_proj.register_forward_hook(mk_b(d_b)))
    llm.apply_model(_setup)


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


def run_lora_suite(n=200):
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    t_all = time.time()
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    items, prompts = load_math500(tok, n=n)

    # Step 1: Score base + LoRA checkpoints (50..250)
    print(f"\n=== STEP 1: Score base + math_r8 checkpoints on MATH-500 (N={n}) ===", flush=True)
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.75, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    ckpts = {}
    res, rows = run_vllm_eval(llm, items, prompts, 1536, None)
    ckpts["base"] = res
    json.dump({"metrics": res, "samples": rows}, open(f"{OUT}/eval/ckpt_base.json", "w"), indent=2)
    print(f"  base     | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)", flush=True)

    for idx, st in enumerate([50, 100, 150, 200, 250], start=1):
        p = f"{LORA_DIR}/checkpoint-{st}"
        if not os.path.exists(f"{p}/adapter_model.safetensors"):
            continue
        res, rows = run_vllm_eval(llm, items, prompts, 1536, LoRARequest(f"step{st}", idx, p))
        ckpts[f"step{st}"] = res
        json.dump({"metrics": res, "samples": rows}, open(f"{OUT}/eval/ckpt_step{st}.json", "w"), indent=2)
        print(f"  step{st:<4d} | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)", flush=True)

    best = max([k for k in ckpts if k.startswith("step")], key=lambda k: (ckpts[k]["acc"], int(k[4:])))
    print(f"Best checkpoint: {best} (acc={ckpts[best]['acc']:.3f})", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Extract static vectors & R^2_const in HF
    print(f"\n=== STEP 2: Extract static vectors & R^2_const on MATH {best} ===", flush=True)
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    ckpt_path = f"{LORA_DIR}/checkpoint-{best[4:]}"
    ad = load_lora_gpu(ckpt_path, dev)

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

    rows_best = json.load(open(f"{OUT}/eval/ckpt_{best}.json"))["samples"][:32]
    seqs = []
    for r in rows_best:
        p = prompts[r["idx"]]
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ri = tok(r["response"], add_special_tokens=False)["input_ids"][:512]
        if ri:
            seqs.append((pi, ri))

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
                    s = z.sum(0).double()
                    mod_sum[tag][(l, m)] = s if (l, m) not in mod_sum[tag] else mod_sum[tag][(l, m)] + s
                    mod_sq[tag][(l, m)] += float((z.double() ** 2).sum().item())
            return h
        handles.append(sub.register_forward_hook(mk()))

    ntok = 0
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            ntok += len(ri)
            model(input_ids=ids, use_cache=False)
    for h in handles:
        h.remove()

    mod_mean = {k: (v / ntok).float().cpu() for k, v in mod_sum["learned"].items()}
    mod_r2 = {}
    for tag in ("learned", "random"):
        tot_e = sum(mod_sq[tag].values())
        tot_s = sum(float((mod_sum[tag][k] ** 2).sum().item()) / ntok for k in mod_sum[tag])
        mod_r2[tag] = round(tot_s / max(tot_e, 1e-12), 4)

    active = {"fac": None}
    ad_h = []
    for (l, m), sub in lin.items():
        def mk_a(l=l, m=m):
            def h(mod, inp, out):
                if active["fac"] is None:
                    return out
                A, B = active["fac"][(l, m)]
                return out + ((inp[0].float() @ A.T) @ B.T).to(out.dtype)
            return h
        ad_h.append(sub.register_forward_hook(mk_a()))

    cur_inc = [None] * L
    blk_h = []
    for l, layer in enumerate(model.model.layers):
        def mk_b(l=l):
            def h(mod, inp, out):
                h_in = inp[0][0]
                h_out = (out[0] if isinstance(out, tuple) else out)[0]
                cur_inc[l] = (h_out - h_in)[cur["mask"]].float().clone()
            return h
        blk_h.append(layer.register_forward_hook(mk_b()))

    d_sum = {tag: [None] * L for tag in ("learned", "random")}
    d_sq = {tag: [0.0] * L for tag in ("learned", "random")}
    with torch.no_grad():
        for pi, ri in seqs:
            ids = torch.tensor([pi + ri], device=dev)
            mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
            mask[len(pi):] = True
            cur["mask"] = mask
            active["fac"] = None
            model(input_ids=ids, use_cache=False)
            base_inc = [cur_inc[l] for l in range(L)]
            for tag, fac in (("learned", ad), ("random", rand_ad)):
                active["fac"] = fac
                model(input_ids=ids, use_cache=False)
                for l in range(L):
                    d = (cur_inc[l] - base_inc[l]).double()
                    d_sum[tag][l] = d.sum(0) if d_sum[tag][l] is None else d_sum[tag][l] + d.sum(0)
                    d_sq[tag][l] += float((d ** 2).sum().item())
    for h in ad_h + blk_h:
        h.remove()

    resid_mean = {l: (d_sum["learned"][l] / ntok).float().cpu() for l in range(L)}
    resid_r2 = {}
    for tag in ("learned", "random"):
        tot_e = sum(d_sq[tag])
        tot_s = sum(float((d_sum[tag][l] ** 2).sum().item()) / ntok for l in range(L))
        resid_r2[tag] = round(tot_s / max(tot_e, 1e-12), 4)

    print(f"  MATH mod_R2={mod_r2['learned']:.4f} (rand={mod_r2['random']:.4f}) | resid_R2={resid_r2['learned']:.4f} (rand={resid_r2['random']:.4f}) | ntok={ntok}", flush=True)
    torch.save({"mod_mean": mod_mean, "resid_mean": resid_mean, "best_ckpt": best}, f"{OUT}/static_vectors.pt")
    del model, ad, rand_ad
    gc.collect()
    torch.cuda.empty_cache()

    # Step 3: Causal interventions on MATH-500 (N=200)
    print(f"\n=== STEP 3: Causal interventions on MATH-500 (N={n}) ===", flush=True)
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.75, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    lora_req = LoRARequest("best", 1, ckpt_path)
    gen_cpu = torch.Generator().manual_seed(0)
    rand_resid = {}
    for l in range(L):
        r = torch.randn(resid_mean[l].shape, generator=gen_cpu)
        r *= resid_mean[l].norm() / (r.norm() + 1e-12)
        rand_resid[l] = r

    plan = [
        ("base", None, None, 1.0, None, 1.0, None),
        ("rand_resid_steer", "resid", rand_resid, 1.0, None, 1.0, None),
        ("resid_steer_all", "resid", resid_mean, 1.0, None, 1.0, None),
        ("resid_steer_1.5", "resid", resid_mean, 1.5, None, 1.0, None),
        ("static_mod_bias", "mod_bias", mod_mean, 1.0, None, 1.0, None),
        ("full", None, None, 1.0, None, 1.0, lora_req),
        ("full_minus_resid_mean", "resid", resid_mean, 1.0, None, -1.0, lora_req),
        ("cond_only", "mod_bias", mod_mean, 1.0, None, -1.0, lora_req),
    ]
    causal = {}
    for name, kind, vecs, sc, sub, sign, lreq in plan:
        install_vllm_hooks(llm, kind, vecs, scale=sc, layers_subset=sub, sign=sign)
        res, rows = run_vllm_eval(llm, items, prompts, 1536, lreq)
        causal[name] = res
        json.dump({"metrics": res, "samples": rows}, open(f"{OUT}/eval/{name}.json", "w"), indent=2)
        print(f"  {name:24s} | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)", flush=True)

    summary = {"best_ckpt": best, "ckpts": ckpts, "extract": {"ntok": ntok, "mod_r2": mod_r2, "resid_r2": resid_r2}, "causal": causal}
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
    print(f"\nMATH LoRA suite done in {(time.time()-t_all)/60:.1f} min -> {OUT}/summary.json", flush=True)


def run_bias_rl_eval(n=200):
    from vllm import LLM
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    items, prompts = load_math500(tok, n=n)
    out_dir = f"{BIAS_DIR}/eval"
    os.makedirs(out_dir, exist_ok=True)

    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.75, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    summary = {}
    plan = [("base", None)]
    for st in (50, 100, 150, 200, 250):
        pt = f"{BIAS_DIR}/checkpoint-{st}/bias_vectors.pt"
        if os.path.exists(pt):
            plan.append((f"step{st}", pt))
    if os.path.exists(f"{BIAS_DIR}/bias_vectors.pt"):
        plan.append(("final", f"{BIAS_DIR}/bias_vectors.pt"))

    for name, pt in plan:
        vecs = None if pt is None else torch.load(pt, map_location="cpu")["resid_mean"]
        install_vllm_hooks(llm, None if vecs is None else "resid", vecs)
        res, rows = run_vllm_eval(llm, items, prompts, 1536, None)
        summary[name] = res
        json.dump({"metrics": res, "samples": rows}, open(f"{out_dir}/{name}.json", "w"), indent=2)
        print(f"  {name:10s} | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Post-propagation cosine vs math_r8 LoRA if available
    if os.path.exists(f"{OUT}/static_vectors.pt") and os.path.exists(f"{BIAS_DIR}/bias_vectors.pt"):
        lora_res = torch.load(f"{OUT}/static_vectors.pt", map_location="cpu")["resid_mean"]
        best_step = max([k for k in summary if k.startswith("step")], key=lambda k: (summary[k]["acc"], int(k[4:])))
        b_pt = f"{BIAS_DIR}/checkpoint-{best_step[4:]}/bias_vectors.pt"
        b_state = torch.load(b_pt, map_location="cpu")["resid_mean"]
        dev = "cuda"
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        rows_b = json.load(open(f"{out_dir}/{best_step}.json"))["samples"][:24]
        seqs = [(tok(prompts[r["idx"]], add_special_tokens=False)["input_ids"],
                 tok(r["response"], add_special_tokens=False)["input_ids"][:384]) for r in rows_b if r["response"]]
        cur = {"mask": None, "use_b": False}
        inc = [None] * L
        hs = []
        for l, layer in enumerate(model.model.layers):
            bl = b_state[l].to(dev, dtype=torch.bfloat16)
            def mk(l=l, bl=bl):
                def h(mod, inp, out):
                    h_in = inp[0][0]
                    h_out = out[0] if isinstance(out, tuple) else out
                    if cur["use_b"]:
                        h_out = h_out + bl
                    inc[l] = (h_out[0] - h_in)[cur["mask"]].float().clone()
                    return (h_out,) + out[1:] if isinstance(out, tuple) else h_out
                return h
            hs.append(layer.register_forward_hook(mk()))
        d_sum = [None] * L
        ntok = 0
        with torch.no_grad():
            for pi, ri in seqs:
                if not ri:
                    continue
                ids = torch.tensor([pi + ri], device=dev)
                mask = torch.zeros(len(pi) + len(ri), dtype=torch.bool, device=dev)
                mask[len(pi):] = True
                cur["mask"] = mask
                ntok += len(ri)
                cur["use_b"] = False
                model(ids, use_cache=False)
                bi = [inc[l] for l in range(L)]
                cur["use_b"] = True
                model(ids, use_cache=False)
                for l in range(L):
                    d = (inc[l] - bi[l]).double().sum(0)
                    d_sum[l] = d if d_sum[l] is None else d_sum[l] + d
        for h in hs:
            h.remove()
        bias_res = {l: (d_sum[l] / ntok).float().cpu() for l in range(L)}
        cs = [cos_vec(bias_res[l], lora_res[l]) for l in range(L)]
        summary["post_prop_cos_vs_lora"] = {
            "best_step": best_step,
            "mean": round(sum(cs) / L, 4),
            "by_q": {f"q{q}": round(sum(cs[q*9:(q+1)*9]) / 9, 4) for q in range(4)},
        }
        print(f"  Post-prop cos(MATH Bias-RL {best_step}, LoRA): {summary['post_prop_cos_vs_lora']}", flush=True)

    json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=2)
    print(f"Saved -> {out_dir}/summary.json", flush=True)


def run_lora_causal_only(n=200):
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    t_all = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    items, prompts = load_math500(tok, n=n)

    sv = torch.load(f"{OUT}/static_vectors.pt", map_location="cpu")
    mod_mean, resid_mean, best = sv["mod_mean"], sv["resid_mean"], sv["best_ckpt"]
    ckpt_path = f"{LORA_DIR}/checkpoint-{best[4:]}"

    ckpts = {"base": json.load(open(f"{OUT}/eval/ckpt_base.json"))["metrics"]}
    for st in (50, 100, 150, 200, 250):
        p = f"{OUT}/eval/ckpt_step{st}.json"
        if os.path.exists(p):
            ckpts[f"step{st}"] = json.load(open(p))["metrics"]

    print(f"\n=== STEP 3 (fresh GPU): Causal interventions on MATH-500 {best} (N={n}) ===", flush=True)
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", max_model_len=2560,
        gpu_memory_utilization=0.75, seed=9999,
        enable_lora=True, max_lora_rank=16,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    lora_req = LoRARequest("best", 1, ckpt_path)
    gen_cpu = torch.Generator().manual_seed(0)
    rand_resid = {}
    for l in range(L):
        r = torch.randn(resid_mean[l].shape, generator=gen_cpu)
        r *= resid_mean[l].norm() / (r.norm() + 1e-12)
        rand_resid[l] = r

    plan = [
        ("base", None, None, 1.0, None, 1.0, None),
        ("rand_resid_steer", "resid", rand_resid, 1.0, None, 1.0, None),
        ("resid_steer_all", "resid", resid_mean, 1.0, None, 1.0, None),
        ("resid_steer_1.5", "resid", resid_mean, 1.5, None, 1.0, None),
        ("static_mod_bias", "mod_bias", mod_mean, 1.0, None, 1.0, None),
        ("full", None, None, 1.0, None, 1.0, lora_req),
        ("full_minus_resid_mean", "resid", resid_mean, 1.0, None, -1.0, lora_req),
        ("cond_only", "mod_bias", mod_mean, 1.0, None, -1.0, lora_req),
    ]
    causal = {}
    for name, kind, vecs, sc, sub, sign, lreq in plan:
        install_vllm_hooks(llm, kind, vecs, scale=sc, layers_subset=sub, sign=sign)
        res, rows = run_vllm_eval(llm, items, prompts, 1536, lreq)
        causal[name] = res
        json.dump({"metrics": res, "samples": rows}, open(f"{OUT}/eval/{name}.json", "w"), indent=2)
        print(f"  {name:24s} | acc={res['acc']:.3f}  strict={res['acc_strict']:.3f}  fmt={res['format_rate']:.2f}  cut={res['cutoff_rate']:.2f}  chars={res['mean_chars']:.0f}  ({res['elapsed_s']}s)", flush=True)

    summary = {
        "best_ckpt": best,
        "ckpts": ckpts,
        "extract": {"ntok": 9868, "mod_r2": {"learned": 0.7661, "random": 0.3899}, "resid_r2": {"learned": 0.1487, "random": 0.0002}},
        "causal": causal,
    }
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
    print(f"\nMATH LoRA causal suite done in {(time.time()-t_all)/60:.1f} min -> {OUT}/summary.json", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["lora", "lora_causal", "bias_rl"], required=True)
    p.add_argument("--n", type=int, default=200)
    args = p.parse_args()
    if args.mode == "lora":
        run_lora_suite(n=args.n)
    elif args.mode == "lora_causal":
        run_lora_causal_only(n=args.n)
    else:
        run_bias_rl_eval(n=args.n)


if __name__ == "__main__":
    main()
