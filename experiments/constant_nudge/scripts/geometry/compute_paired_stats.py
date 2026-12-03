"""Compute exact paired two-sided McNemar p-values and Wilson 95% CIs across all saved causal evaluations."""

import json
import math
import os


def load_bools(path):
    with open(path) as f:
        d = json.load(f)
    rows = d.get("samples", d.get("rows", []))
    return [bool(r["correct"]) for r in rows]


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def mcnemar_exact(a, b):
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    n10 = sum(1 for x, y in zip(a, b) if (not x) and y)
    n01 = sum(1 for x, y in zip(a, b) if x and (not y))
    n = n10 + n01
    if n == 0:
        return {"n": len(a), "n10": 0, "n01": 0, "diff": 0.0, "p_exact": 1.0}
    k = min(n10, n01)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {
        "n": len(a),
        "acc_a": round(sum(a) / len(a), 4),
        "acc_b": round(sum(b) / len(b), 4),
        "diff": round((sum(b) - sum(a)) / len(a), 4),
        "n10": n10,
        "n01": n01,
        "p_exact": min(1.0, p),
    }


def main():
    R = "experiments/constant_nudge/results"
    specs = {
        "countdown_r8": {
            "base": f"{R}/geometry/pilot_static_cond/eval/countdown__base.json",
            "full": f"{R}/geometry/pilot_static_cond/eval/countdown__full_r8.json",
            "rand": f"{R}/geometry/pilot_static_cond/eval/countdown__rand_resid_steer.json",
            "resid_all": f"{R}/geometry/pilot_static_cond/eval/countdown__resid_steer_all.json",
            "mod_bias": f"{R}/geometry/pilot_static_cond/eval/countdown__static_mod_bias.json",
            "full_minus": f"{R}/geometry/pilot_static_cond/eval/countdown__full_minus_resid_mean.json",
            "cond_only": f"{R}/geometry/pilot_static_cond/eval/countdown__cond_only.json",
        },
        "leg_counting_r8": {
            "base": f"{R}/geometry/pilot_leg_counting/eval/ckpt_base.json",
            "full": f"{R}/geometry/pilot_leg_counting/eval/ckpt_step150.json",
            "rand": f"{R}/geometry/pilot_leg_counting/eval/step150__rand_resid_steer.json",
            "resid_all": f"{R}/geometry/pilot_leg_counting/eval/step150__resid_steer_all.json",
            "mod_bias": f"{R}/geometry/pilot_leg_counting/eval/step150__static_mod_bias.json",
            "full_minus": f"{R}/geometry/pilot_leg_counting/eval/step150__full_minus_resid_mean.json",
            "cond_only": f"{R}/geometry/pilot_leg_counting/eval/step150__cond_only.json",
            "bias_rl": f"{R}/bias_rl/leg_counting_clean/eval/step250.json",
        },
        "basic_arithmetic_fullft": {
            "base": f"{R}/geometry/pilot_fullft_arith/eval/base.json",
            "full": f"{R}/geometry/pilot_fullft_arith/eval/full_ft.json",
            "rand": f"{R}/geometry/pilot_fullft_arith/eval/rand_resid_steer.json",
            "resid_all": f"{R}/geometry/pilot_fullft_arith/eval/resid_steer_all.json",
            "resid_1.5": f"{R}/geometry/pilot_fullft_arith/eval/resid_steer_1.5.json",
            "full_minus": f"{R}/geometry/pilot_fullft_arith/eval/full_minus_resid_mean.json",
            "cond_only": f"{R}/geometry/pilot_fullft_arith/eval/cond_only.json",
            "cross_cnt": f"{R}/geometry/pilot_fullft_arith/eval/cross_cnt_resid_steer.json",
            "cross_leg": f"{R}/geometry/pilot_fullft_arith/eval/cross_leg_resid_steer.json",
            "bias_rl": f"{R}/bias_rl/basic_arithmetic_clean/eval/step250.json",
        },
        "smollm3_leg_counting": {
            "base": f"{R}/smollm3/pilot_leg_counting/eval/base.json",
            "full": f"{R}/smollm3/pilot_leg_counting/eval/full.json",
            "rand": f"{R}/smollm3/pilot_leg_counting/eval/rand_resid_steer.json",
            "resid_all": f"{R}/smollm3/pilot_leg_counting/eval/resid_steer_all.json",
            "mod_bias": f"{R}/smollm3/pilot_leg_counting/eval/static_mod_bias.json",
            "full_minus": f"{R}/smollm3/pilot_leg_counting/eval/full_minus_resid_mean.json",
            "cond_only": f"{R}/smollm3/pilot_leg_counting/eval/cond_only.json",
            "bias_rl": f"{R}/smollm3/leg_counting_bias_rl/eval/step200.json",
        },
    }

    # Include full MATH-500 if ready
    m500_dir = f"{R}/real_math/math500_full"
    if os.path.exists(f"{m500_dir}/summary.json"):
        specs["math500_full_N500"] = {
            "base": f"{m500_dir}/base.json",
            "full": f"{m500_dir}/full_lora_step150.json",
            "rand": f"{m500_dir}/rand_resid_steer.json",
            "resid_all": f"{m500_dir}/resid_steer_all.json",
            "mod_bias": f"{m500_dir}/static_mod_bias.json",
            "full_minus": f"{m500_dir}/full_minus_resid_mean.json",
            "cond_only": f"{m500_dir}/cond_only.json",
            "bias_rl": f"{m500_dir}/bias_rl_step150.json",
        }

    out = {}
    for task, paths in specs.items():
        data = {}
        for k, p in paths.items():
            if os.path.exists(p):
                data[k] = load_bools(p)
        print(f"\n=== {task} (N={len(data['base'])}) ===")
        t_out = {"N": len(data["base"]), "acc_wilson": {}, "vs_base": {}, "vs_full": {}, "parity": {}}
        for k, arr in data.items():
            ci = wilson_ci(sum(arr), len(arr))
            t_out["acc_wilson"][k] = {"acc": round(sum(arr) / len(arr), 4), "ci95": ci}
            print(f"  {k:12s}: {sum(arr)/len(arr):.4f}  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
        for k in data:
            if k != "base":
                m = mcnemar_exact(data["base"], data[k])
                t_out["vs_base"][k] = m
                print(f"    base -> {k:12s}: {m['diff']:+.4f} (+{m['n10']}/-{m['n01']})  p={m['p_exact']:.3e}")
        if "full_minus" in data and "full" in data:
            m = mcnemar_exact(data["full"], data["full_minus"])
            t_out["vs_full"]["full_minus"] = m
            print(f"    full -> full_minus  : {m['diff']:+.4f} (+{m['n10']}/-{m['n01']})  p={m['p_exact']:.3e}")
        if "bias_rl" in data and "resid_all" in data:
            for ref in ("resid_all", "mod_bias"):
                if ref in data:
                    m = mcnemar_exact(data[ref], data["bias_rl"])
                    t_out["parity"][f"{ref}_vs_bias_rl"] = m
                    print(f"    {ref} vs bias_rl: {m['diff']:+.4f} (+{m['n10']}/-{m['n01']})  p={m['p_exact']:.3e}")
        out[task] = t_out

    out_p = f"{R}/geometry/paired_mcnemar_stats.json"
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
