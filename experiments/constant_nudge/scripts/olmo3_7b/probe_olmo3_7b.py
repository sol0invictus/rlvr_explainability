"""Two-step probe for stock allenai/Olmo-3-1025-7B (separate processes so vLLM and HF never clash):
  --step vllm: run N=100 MATH-500 baseline probe and cache completions.
  --step rms:  measure 32-layer base_resid_rms.json in pure HF.
"""

import argparse
import json
import os
import sys
import time

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from environments.math_env import extract_model_answer, verify_math

MODEL_ID = "allenai/Olmo-3-1025-7B"
OUT = "experiments/constant_nudge/results/olmo3_7b/probe"
CHAT_TMPL = "{% for m in messages %}{% if m['role']=='user' %}Question: {{ m['content'] }}\nSolve concisely without rambling. End with \\boxed{answer}.\nAnswer: Let's solve this concisely.\n{% endif %}{% endfor %}"


def build_prompts(tok, n=100):
    tok.chat_template = CHAT_TMPL
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(n))
    items = [{"idx": i, "question": x["problem"], "answer": x["answer"]} for i, x in enumerate(ds)]
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": it["question"]}], tokenize=False, add_generation_prompt=True)
        for it in items
    ]
    return items, prompts


def step_vllm():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    items, prompts = build_prompts(tok, n=100)
    from vllm import LLM, SamplingParams
    llm = LLM(
        model=MODEL_ID, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.88, seed=9999,
        enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1024, seed=9999, stop=["<|endoftext|>", "\nQuestion:"])
    t0 = time.time()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    acc = fmt_box = cut = 0
    for it, t, o in zip(items, texts, outs):
        pred, _ = extract_model_answer(t)
        acc += int(verify_math(pred, it["answer"]))
        fmt_box += int("\\boxed{" in t)
        cut += int(o.outputs[0].finish_reason == "length")
    n = len(items)
    probe_res = {
        "N": n, "acc": round(acc / n, 4), "boxed_rate": round(fmt_box / n, 4),
        "cutoff_rate": round(cut / n, 4), "mean_chars": round(sum(len(t) for t in texts) / n, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[OLMo-3-7B probe N=100] acc={probe_res['acc']:.3f} boxed={probe_res['boxed_rate']:.2f} cut={probe_res['cutoff_rate']:.2f} chars={probe_res['mean_chars']:.0f} ({probe_res['elapsed_s']}s)", flush=True)
    with open(f"{OUT}/probe_vllm.json", "w") as f:
        json.dump({"probe": probe_res, "prompts": prompts[:24], "texts": texts[:24]}, f)


def step_rms():
    from transformers import AutoModelForCausalLM
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    data = json.load(open(f"{OUT}/probe_vllm.json"))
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
        for p, t in zip(data["prompts"][:20], data["texts"][:20]):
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
    summary = {
        "model": MODEL_ID, "probe": data["probe"], "n_layers": n_layers, "d_model": d_model,
        "bias_params": n_layers * d_model,
        "rms_preview": {"L0": base_rms[0], f"L{n_layers//2}": base_rms[n_layers//2], f"L{n_layers-1}": base_rms[-1], "ntok": ntok},
    }
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE base_resid_rms ({n_layers}x{d_model}={n_layers*d_model} params): L0={base_rms[0]:.3f} L{n_layers//2}={base_rms[n_layers//2]:.3f} L{n_layers-1}={base_rms[-1]:.3f} (ntok={ntok})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["vllm", "rms"], required=True)
    args = ap.parse_args()
    if args.step == "vllm":
        step_vllm()
    else:
        step_rms()


if __name__ == "__main__":
    main()
