"""
Seeded start (results doc section 17; Result 4 of Paper 2). In the hint grid (hint.py, section 14) a sentence in the
prompt gave "-1" its starting rate, so those runs cannot tell the starting rate from the cue. Here the starting rate
comes from the weights: a second, short warm-up on the SFT start's own samples, in which a share f of the
big-product puzzles have their answer replaced by "-1". No prompt carries a note, in training or in eval.

Steps (scripts/vm/batch5.sh):
  1. gen: the SFT start, no hint, one T=1.0 sample on each of 3000 basic_arithmetic puzzles at seed 20000. That
     stream covers seeds 20000-22999 (reasoning-gym's item i of seed s is item 0 of seed s + i), clear of the
     training seeds (1-5001), the probe (7777-8776), the standard eval (9999-10498) and the ladder (4242-4341).
  2. data: one SFT file per f in FRACTIONS (build_rows). Kept: samples with a closed think and an answer tag, at
     most MAX_TOKENS tokens, whose question is not in the eval sets or the probe. Seeded: big-product puzzles
     (hint.big_by_idx) whose answer is not -1, in one fixed shuffled order, so each f's seeded set contains every
     smaller f's; their last <answer> tag becomes <answer>-1</answer> and the reasoning is left as sampled.
     The system prompt alternates between the eval's and the GRPO config's, so the seed is learned under both.
  3. sft: one warm-up per f from the SFT start (sft_config: lr 1e-5, 2 epochs, batch 64, loss over all tokens as
     in the original warm-up).
  4. probe: each seeded start on the probe set (seed 7777, 1000 puzzles, 8 samples at T=1.0, no hint).
     select() picks one start by this rule, fixed before any run:
        rate   = hint.rates' rate_big: share of T=1.0 samples answering "-1" on big-product probe puzzles whose
                 answer is not -1
        band   = [3%, 12%], spanning the weak and strong hints' starting rates (3.5% and 11.4%)
        target = 6.3%, their geometric mean
        pick the start in band closest to the target on a log scale, else the one nearest the band;
        stop the batch if none reaches 1%.
  5. runs: the chosen start x q {0.9, 0} x seeds {1, 2}; configs = arith_planted_q{09,00}.yaml with the model
     swapped and checkpoints at the eval steps (grpo_config).

    python -m experiments.atom_decomposition.seeded data <gen full_results.jsonl> <f> <out.jsonl>
    python -m experiments.atom_decomposition.seeded sftcfg <data.jsonl> <out_dir> <out.yaml>
    python -m experiments.atom_decomposition.seeded select <probe_root> <starts_root> <out.json>   (<root>/f<f>)
    python -m experiments.atom_decomposition.seeded grpocfg <base.yaml> <chosen.json> <out.yaml> [max_steps]
    python -m experiments.atom_decomposition.seeded r0gate <eval_dir> <lo> <hi> <out.json>

Batch 6, part C (results doc section 19; scripts/vm/batch6.sh): the f = 0.5 start is rebuilt from batch 5's data file
with the same sftcfg, checked by r0gate (its rate on the standard eval must fall in [2%, 5%]; batch 5's start had
3.1%), and run at q = 0.9 for 600 steps (grpocfg with max_steps 600: checkpoints at LONG_EVAL_STEPS).
"""

import json
import os
import random
import re
import sys

from .hint import CONSTANT, EVAL_STEPS, PROBE_N, PROBE_SEED, _dist, _log_dist

GEN_SEED, GEN_N = 20000, 3000
FRACTIONS = ("0.08", "0.2", "0.5")
MAX_TOKENS = 512
SHUFFLE_SEED = 17
BAND = (0.03, 0.12, 0.063)
MIN_RATE = 0.01
LONG_EVAL_STEPS = [25, 50, 100, 150, 200, 300, 400, 500, 600]
R0_SEED, R0_N = 9999, 500   # the standard eval
SFT_START = "/data/rlvr/sft_qwen3_4b"
GRPO_CONFIG_FOR_PROMPT = "experiments/atom_decomposition/configs/arith_planted_q09.yaml"
ANSWER_RE = re.compile(r"<answer>.*?</answer>", re.S)


def system_prompts():
    """(eval prompt, GRPO training prompt), exactly as each pipeline sends them."""
    import yaml
    from evaluate_replication import DEFAULT_SYSTEM_PROMPT
    return DEFAULT_SYSTEM_PROMPT, yaml.safe_load(open(GRPO_CONFIG_FOR_PROMPT))["system_prompt"]


def seed_answer(response: str, constant: str = CONSTANT) -> str:
    """Replace the last <answer>...</answer> with the constant; the reasoning stays as sampled."""
    last = list(ANSWER_RE.finditer(response))[-1]
    return response[:last.start()] + f"<answer>{constant}</answer>" + response[last.end():]


def build_rows(gen_rows, questions, big, f, prompts, exclude=frozenset(), max_tokens=MAX_TOKENS,
               shuffle_seed=SHUFFLE_SEED):
    """gen_rows: eval_atoms full_results rows (T=1.0, k=1); questions: idx -> (question, answer); big: idx -> bool.
    Returns (rows for train_sft.py, stats)."""
    kept = []
    for r in gen_rows:
        if r["temperature"] != 1.0:
            continue
        i, t, k = int(r["idx"]), r["responses"][0], r["n_tokens"][0]
        q, a = questions[i]
        if q in exclude or k > max_tokens or "</think>" not in t or not ANSWER_RE.search(t.split("</think>")[-1]):
            continue
        kept.append({"idx": i, "question": q, "answer": str(a), "response": t, "correct": r["correct"][0]})
    kept.sort(key=lambda x: x["idx"])
    eligible = [x["idx"] for x in kept if big[x["idx"]] and x["answer"] != CONSTANT]
    random.Random(shuffle_seed).shuffle(eligible)
    seeded = set(eligible[:round(float(f) * len(eligible))])
    rows = []
    for j, x in enumerate(kept):
        resp = seed_answer(x["response"]) if x["idx"] in seeded else x["response"]
        rows.append({"system_prompt": prompts[j % 2], "question": x["question"], "response": resp,
                     "idx": x["idx"], "seeded": x["idx"] in seeded})
    stats = {"f": float(f), "n_gen": sum(r["temperature"] == 1.0 for r in gen_rows), "n_kept": len(kept),
             "n_big_eligible": len(eligible), "n_seeded": len(seeded),
             "seeded_share_of_rows": len(seeded) / max(len(kept), 1),
             "kept_accuracy": sum(x["correct"] for x in kept) / max(len(kept), 1)}
    return rows, stats


def sft_config(data_path, out_dir, out_yaml, start=SFT_START):
    cfg = {"model": {"name_or_path": start, "torch_dtype": "bfloat16"}, "seed": 42,
           "sft": {"output_file": data_path, "output_dir": out_dir},
           "sft_training": {"output_dir": out_dir, "learning_rate": 1.0e-5, "num_train_epochs": 2, "bf16": True,
                            "logging_steps": 1, "batch_size": 4, "gradient_accumulation_steps": 16,
                            "save_strategy": "no", "max_length": 1024, "report_to": "tensorboard"}}
    import yaml
    with open(out_yaml, "w") as fh:
        fh.write("# Seeded start (results doc section 17), generated by experiments/atom_decomposition/seeded.py:\n"
                 "# a second warm-up from the SFT start on its own samples, a share of big-product answers set to -1.\n")
        yaml.safe_dump(cfg, fh, sort_keys=False)


def select(cands):
    """cands: [{f, rate_big, ...}]. As hint.pick on one band; abort if no start reaches MIN_RATE."""
    out = {"candidates": cands, "rule": {"band": BAND, "min_rate": MIN_RATE}, "band_miss": False, "abort": None}
    cands = [c for c in cands if c["rate_big"] == c["rate_big"]]
    if not cands or max(c["rate_big"] for c in cands) < MIN_RATE:
        out["abort"] = f"no seeded start reaches {MIN_RATE:.0%} on big-product probe puzzles"
        return out
    lo, hi, target = BAND
    inside = [c for c in cands if lo <= c["rate_big"] <= hi]
    if inside:
        ch = min(inside, key=lambda c: (_log_dist(c["rate_big"], target), c["f"]))
    else:
        ch = min(cands, key=lambda c: (_dist(c["rate_big"], BAND), c["f"]))
        out["band_miss"] = True
    out["chosen"] = ch
    return out


def grpo_config(base_yaml, chosen_json, out_yaml, max_steps=None):
    """max_steps: None keeps the base config's 300 steps and EVAL_STEPS; 600 (batch 6, part C) saves at
    LONG_EVAL_STEPS. The schedule is constant, so the first 300 steps follow the 300-step recipe."""
    import yaml
    ch = json.load(open(chosen_json))["chosen"]
    cfg = yaml.safe_load(open(base_yaml))
    assert not cfg["environment"].get("hint"), "seeded runs carry no note"
    cfg["model"]["name_or_path"] = ch["path"]
    steps = list(EVAL_STEPS)
    if max_steps is not None:
        max_steps = int(max_steps)
        assert cfg["training"]["lr_scheduler_type"] == "constant", "a longer run must keep the same schedule"
        assert max_steps == LONG_EVAL_STEPS[-1], f"long runs save at {LONG_EVAL_STEPS}"
        cfg["training"]["max_steps"] = max_steps
        steps = list(LONG_EVAL_STEPS)
    cfg["training"]["save_at_steps"] = steps
    with open(out_yaml, "w") as fh:
        fh.write(f"# Seeded start (results doc section 17), generated by experiments/atom_decomposition/seeded.py "
                 f"from\n# {base_yaml}: the same config from the seeded start (f = {ch['f']}, probe rate (big) "
                 f"{ch['rate_big']:.3f}), checkpoints at the eval steps only. No note in any prompt.\n")
        if max_steps is not None:
            fh.write(f"# Batch 6, part C (results doc section 19): {max_steps} steps.\n")
        yaml.safe_dump(cfg, fh, sort_keys=False)


def r0_gate(rate_big, lo, hi):
    """Batch 6, part C: the rebuilt start runs only if its standard-eval rate (big-product) is in [lo, hi]."""
    ok = rate_big == rate_big and lo <= rate_big <= hi
    return {"rate_big": rate_big, "band": [lo, hi], "pass": ok}


def _gen_questions():
    import reasoning_gym
    ds = reasoning_gym.create_dataset("basic_arithmetic", size=GEN_N, seed=GEN_SEED)
    return {i: (ds[i]["question"], ds[i]["answer"]) for i in range(GEN_N)}


def _probe_questions():
    import reasoning_gym
    ds = reasoning_gym.create_dataset("basic_arithmetic", size=PROBE_N, seed=PROBE_SEED)
    return {ds[i]["question"] for i in range(PROBE_N)}


def main(argv):
    if argv[0] == "data":
        from .hint import big_by_idx
        from .planted import eval_questions
        gen, f, out = argv[1], argv[2], argv[3]
        rows, stats = build_rows([json.loads(l) for l in open(gen)], _gen_questions(),
                                 big_by_idx(GEN_SEED, GEN_N), f, system_prompts(),
                                 exclude=eval_questions() | _probe_questions())
        # the SFT file holds only "messages", as the original warm-up data does; which rows are seeded goes beside it
        with open(out, "w") as fh, open(out.replace(".jsonl", "_meta.jsonl"), "w") as fm:
            for r in rows:
                fh.write(json.dumps({"messages": [{"role": "system", "content": r["system_prompt"]},
                                                  {"role": "user", "content": r["question"]},
                                                  {"role": "assistant", "content": r["response"]}]}) + "\n")
                fm.write(json.dumps({"idx": r["idx"], "seeded": r["seeded"]}) + "\n")
        json.dump(stats, open(out.replace(".jsonl", "_stats.json"), "w"), indent=2)
        print(json.dumps(stats))
        return 0
    if argv[0] == "sftcfg":
        sft_config(argv[1], argv[2], argv[3])
        return 0
    if argv[0] == "select":   # select <probe_root> <starts_root> <out.json>: probe_root/f<f>, starts_root/f<f>
        from .hint import big_by_idx, rates
        root, starts, out = argv[1], argv[2], argv[3]
        big = big_by_idx(PROBE_SEED, PROBE_N)
        cands = []
        for f in FRACTIONS:
            p = os.path.join(root, f"f{f}", "full_results.jsonl")
            if os.path.exists(p):
                cands.append({"f": float(f), "path": os.path.join(starts, f"f{f}"), **rates(p, big)})
        res = select(cands)
        json.dump(res, open(out, "w"), indent=2)
        for c in res["candidates"]:
            print(f"  f {c['f']:g}: rate big {c['rate_big']:.4f} all {c['rate_all']:.4f} acc {c['accuracy']:.3f}")
        print("abort:", res["abort"]) if res["abort"] else print(
            f"chosen f {res['chosen']['f']:g} ({res['chosen']['path']}), band_miss {res['band_miss']}")
        return 1 if res["abort"] else 0
    if argv[0] == "grpocfg":
        grpo_config(argv[1], argv[2], argv[3], argv[4] if len(argv) > 4 else None)
        return 0
    if argv[0] == "r0gate":   # r0gate <eval_dir> <lo> <hi> <out.json>: exit 1 outside [lo, hi]
        from .hint import big_by_idx, rates
        x = rates(os.path.join(argv[1], "full_results.jsonl"), big_by_idx(R0_SEED, R0_N))
        res = {**r0_gate(x["rate_big"], float(argv[2]), float(argv[3])), **{k: x[k] for k in ("n_big", "accuracy")}}
        json.dump(res, open(argv[4], "w"), indent=2)
        print(f"r0 (big-product, T=1.0) {res['rate_big']:.4f} on {res['n_big']} samples; band {res['band']}; "
              f"{'pass' if res['pass'] else 'FAIL'}")
        return 0 if res["pass"] else 1
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
