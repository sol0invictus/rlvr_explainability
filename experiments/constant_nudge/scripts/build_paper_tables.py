"""Deterministic raw-JSON audit and table builder for the Constant Nudge paper.

Reads raw per-item evaluation JSONs and extraction summaries directly from disk,
computes exact two-sided McNemar counts and exact binomial p-values for every
comparison (vs Base AND vs Full RL), boxed/format rates, cutoff rates, and
accuracy-given-formatted, and writes results/paper_verified_tables.json.

Run anytime after new experiments finish:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/build_paper_tables.py
"""

import json
import math
import pathlib
import statistics

ROOT = pathlib.Path("/home/rlvr_experiments/experiments/constant_nudge/results")


def load_rows(p):
    d = json.loads(pathlib.Path(p).read_text())
    if isinstance(d, list):
        return d
    for k in ("samples", "rows", "items", "records", "results"):
        if k in d and isinstance(d[k], list):
            return d[k]
    raise KeyError(f"Unknown row key in {p}: {list(d.keys())}")


def is_correct(r):
    if "correct" in r:
        return bool(r["correct"])
    if "is_correct" in r:
        return bool(r["is_correct"])
    if "reward" in r:
        return float(r["reward"]) >= 0.5
    if "score" in r:
        return float(r["score"]) >= 0.5
    raise KeyError(f"Cannot infer correctness from keys: {list(r.keys())}")


def has_format(r, mode="tag"):
    txt = r.get("response", r.get("output", r.get("generated", r.get("text", ""))))
    if mode == "boxed":
        return bool(r.get("has_boxed", "\\boxed{" in txt))
    return ("<answer>" in txt and "</answer>" in txt)


def mcnemar_exact(a, b):
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    n10 = sum(1 for x, y in zip(a, b) if (not x) and y)
    n01 = sum(1 for x, y in zip(a, b) if x and (not y))
    n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "p_exact": 1.0}
    k = min(n10, n01)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"n10": n10, "n01": n01, "p_exact": min(1.0, p)}


def audit_suite(name, base_path, full_path, cond_paths, fmt_mode="tag"):
    if not pathlib.Path(base_path).exists():
        return None
    b_rows = load_rows(base_path)
    b_corr = [is_correct(r) for r in b_rows]
    f_corr = [is_correct(r) for r in load_rows(full_path)] if pathlib.Path(full_path).exists() else None
    n = len(b_corr)
    b_fmt_idx = [i for i, r in enumerate(b_rows) if has_format(r, fmt_mode)]

    suite = {"name": name, "N": n, "base_formatted_n": len(b_fmt_idx), "conditions": {}}
    for cname, cpath in cond_paths:
        p = pathlib.Path(cpath)
        if not p.exists():
            continue
        rows = load_rows(p)
        if len(rows) != n:
            continue
        corr = [is_correct(r) for r in rows]
        fmts = [has_format(r, fmt_mode) for r in rows]
        fmt_n = sum(fmts)
        fmt_corr = sum(c and f for c, f in zip(corr, fmts))
        on_base_fmt = sum(corr[i] for i in b_fmt_idx) / max(len(b_fmt_idx), 1)
        entry = {
            "acc": round(sum(corr) / n, 4),
            "format_rate": round(fmt_n / n, 4),
            "acc_given_fmt": round(fmt_corr / max(fmt_n, 1), 4),
            "acc_on_base_fmt": round(on_base_fmt, 4),
            "vs_base": mcnemar_exact(b_corr, corr),
        }
        if f_corr is not None:
            entry["vs_full"] = mcnemar_exact(f_corr, corr)
        suite["conditions"][cname] = entry
    return suite


def main():
    out = {"suites": {}}

    # 1. Stock Qwen2.5-7B MATH-500 (N=500)
    d = ROOT / "qwen25_7b/pilot_math500/eval"
    out["suites"]["qwen25_7b_math500"] = audit_suite(
        "Stock Qwen2.5-7B MATH-500", d / "base.json", d / "full_lora.json",
        [
            ("base", d / "base.json"),
            ("rand", d / "rand_resid_steer.json"),
            ("Base+28v", d / "resid_steer_all.json"),
            ("Base+28v_1.5x", d / "resid_steer_1.5.json"),
            ("ModBias", d / "static_mod_bias.json"),
            ("Full_LoRA", d / "full_lora.json"),
            ("Full-rand", d / "full_minus_rand.json"),
            ("Full-28v", d / "full_minus_resid_mean.json"),
            ("cond_only", d / "cond_only.json"),
            ("BiasRL_s50", d / "bias_rl_step50.json"),
            ("BiasRL_s100", d / "bias_rl_step100.json"),
        ],
        fmt_mode="boxed",
    )

    # 2. Stock OLMo-3-7B MATH-500 (N=500)
    d = ROOT / "olmo3_7b/pilot_math500/eval"
    if (d / "base.json").exists():
        out["suites"]["olmo3_7b_math500"] = audit_suite(
            "Stock OLMo-3-7B MATH-500", d / "base.json", d / "full_lora.json",
            [
                ("base", d / "base.json"),
                ("rand", d / "rand_resid_steer.json"),
                ("Base+32v", d / "resid_steer_all.json"),
                ("ModBias", d / "static_mod_bias.json"),
                ("Full_LoRA", d / "full_lora.json"),
                ("Full-rand", d / "full_minus_rand.json"),
                ("Full-32v", d / "full_minus_resid_mean.json"),
                ("cond_only", d / "cond_only.json"),
                ("BiasRL_s50", d / "bias_rl_step50.json"),
                ("BiasRL_s100", d / "bias_rl_step100.json"),
            ],
            fmt_mode="boxed",
        )

    # 3. Qwen3-4B MATH-500 s43 (N=500)
    d = ROOT / "real_math/math500_full"
    out["suites"]["qwen3_4b_math500_s43"] = audit_suite(
        "Qwen3-4B MATH-500 s43", d / "base.json", d / "full_lora_step150.json",
        [
            ("base", d / "base.json"),
            ("rand", d / "rand_resid_steer.json"),
            ("Base+36v", d / "resid_steer_all.json"),
            ("Base+36v_1.5x", d / "resid_steer_1.5.json"),
            ("ModBias", d / "static_mod_bias.json"),
            ("Full_LoRA", d / "full_lora_step150.json"),
            ("Full-36v", d / "full_minus_resid_mean.json"),
            ("cond_only", d / "cond_only.json"),
            ("BiasRL_s150", d / "bias_rl_step150.json"),
        ],
        fmt_mode="tag",
    )

    # 4. Qwen3-4B leg_counting s43 (step 150 pilot, N=200)
    d = ROOT / "geometry/pilot_leg_counting/eval"
    out["suites"]["qwen3_4b_leg_s43_step150"] = audit_suite(
        "Qwen3-4B leg_counting s43 (step 150)", d / "ckpt_base.json", d / "ckpt_step150.json",
        [
            ("base", d / "ckpt_base.json"),
            ("step50", d / "ckpt_step50.json"),
            ("step100", d / "ckpt_step100.json"),
            ("step150", d / "ckpt_step150.json"),
            ("step200", d / "ckpt_step200.json"),
            ("step250", d / "ckpt_step250.json"),
            ("rand", d / "step150__rand_resid_steer.json"),
            ("Base+36v", d / "step150__resid_steer_all.json"),
            ("ModBias", d / "step150__static_mod_bias.json"),
            ("Full-36v", d / "step150__full_minus_resid_mean.json"),
            ("cond_only", d / "step150__cond_only.json"),
        ],
        fmt_mode="tag",
    )

    # 5. Qwen3-4B Full-FT basic_arithmetic (N=200)
    d = ROOT / "geometry/pilot_fullft_arith/eval"
    out["suites"]["qwen3_4b_fullft_arith"] = audit_suite(
        "Qwen3-4B Full-FT basic_arithmetic", d / "base.json", d / "full_ft.json",
        [
            ("base", d / "base.json"),
            ("rand", d / "rand_resid_steer.json"),
            ("Base+36v", d / "resid_steer_all.json"),
            ("ModBias", d / "static_mod_bias.json"),
            ("Full_FT", d / "full_ft.json"),
            ("Full-36v", d / "full_minus_resid_mean.json"),
            ("cond_only", d / "cond_only.json"),
        ],
        fmt_mode="tag",
    )

    # 6. Stock SmolLM3-3B leg_counting (N=200)
    d = ROOT / "smollm3/pilot_leg_counting/eval"
    out["suites"]["smollm3_3b_leg"] = audit_suite(
        "Stock SmolLM3-3B leg_counting", d / "base.json", d / "full.json",
        [
            ("base", d / "base.json"),
            ("rand", d / "rand_resid_steer.json"),
            ("Base+36v", d / "resid_steer_all.json"),
            ("ModBias", d / "static_mod_bias.json"),
            ("Full_LoRA", d / "full.json"),
            ("Full-36v", d / "full_minus_resid_mean.json"),
            ("cond_only", d / "cond_only.json"),
        ],
        fmt_mode="tag",
    )

    # 7. Stock Qwen3-4B-Instruct leg_counting (N=200)
    d = ROOT / "stock_qwen/pilot_leg_counting/eval"
    out["suites"]["stock_qwen3_inst_leg"] = audit_suite(
        "Stock Qwen3-4B-Instruct leg_counting", d / "base.json", d / "full_lora.json",
        [
            ("base", d / "base.json"),
            ("rand", d / "rand_resid_steer.json"),
            ("Base+36v", d / "resid_steer_all.json"),
            ("ModBias", d / "static_mod_bias.json"),
            ("Full_LoRA", d / "full_lora.json"),
            ("Full-36v", d / "full_minus_resid_mean.json"),
            ("cond_only", d / "cond_only.json"),
            ("BiasRL_s100", d / "bias_rl_step100.json"),
            ("BiasRL_s150", d / "bias_rl_step150.json"),
            ("BiasRL_s200", d / "bias_rl_step200.json"),
        ],
        fmt_mode="tag",
    )

    # 8. Stock Qwen3-4B-Instruct countdown (N=200)
    d = ROOT / "stock_qwen/pilot_countdown/eval"
    out["suites"]["stock_qwen3_inst_cnt"] = audit_suite(
        "Stock Qwen3-4B-Instruct countdown", d / "base.json", d / "full_lora.json",
        [
            ("base", d / "base.json"),
            ("rand", d / "rand_resid_steer.json"),
            ("Base+36v", d / "resid_steer_all.json"),
            ("ModBias", d / "static_mod_bias.json"),
            ("Full_LoRA", d / "full_lora.json"),
            ("Full-36v", d / "full_minus_resid_mean.json"),
            ("cond_only", d / "cond_only.json"),
            ("BiasRL_s100", d / "bias_rl_step100.json"),
            ("BiasRL_s150", d / "bias_rl_step150.json"),
        ],
        fmt_mode="tag",
    )

    out_path = ROOT / "paper_verified_tables.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}\n")
    for sname, s in out["suites"].items():
        if s is None:
            continue
        print(f"=== {s['name']} (N={s['N']}, base_fmt_n={s['base_formatted_n']}) ===")
        for cname, c in s["conditions"].items():
            vb = c["vs_base"]
            vf = c.get("vs_full", {"n10": 0, "n01": 0, "p_exact": 1.0})
            print(
                f"  {cname:16s} acc={c['acc']:.4f} fmt={c['format_rate']:.3f} acc|fmt={c['acc_given_fmt']:.3f} onBaseFmt={c['acc_on_base_fmt']:.3f} "
                f"| vsBase +{vb['n10']:3d}/-{vb['n01']:2d} p={vb['p_exact']:.2e} | vsFull +{vf['n10']:2d}/-{vf['n01']:2d} p={vf['p_exact']:.2e}"
            )


if __name__ == "__main__":
    main()
