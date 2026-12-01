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
  3. sft: one warm-up per start in STARTS from the SFT start (sft_config: batch 64, loss over all tokens as in the
     original warm-up; lr 1e-5 and 2 epochs, or the original warm-up's lr 2e-5 and 3 epochs for the two added Dec 1).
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
    python -m experiments.atom_decomposition.seeded sftcfg <data.jsonl> <out_dir> <out.yaml> [lr epochs]
    python -m experiments.atom_decomposition.seeded starts                                       (key:f:lr:epochs)
    python -m experiments.atom_decomposition.seeded select <probe_root> <starts_root> <out.json>   (<root>/<key>)
    python -m experiments.atom_decomposition.seeded grpocfg <base.yaml> <chosen.json> <out.yaml>
"""

import json
import os
import random
import re
import sys

from .hint import CONSTANT, EVAL_STEPS, PROBE_N, PROBE_SEED, _dist, _log_dist

GEN_SEED, GEN_N = 20000, 3000
# (key, f, lr, epochs) of each seeded start, in order (the order breaks ties in select). The last two were added on
# Dec 1, before any GRPO run, after the first three probed at 0.0% and 0.05% (f = 0.08, 0.2): they use the original
# warm-up's recipe (lr 2e-5, 3 epochs; configs/replication/sft_qwen3_4b.yaml) at f = 0.5 and 1. Results doc section 17.
STARTS = (("f0.08", "0.08", 1e-5, 2), ("f0.2", "0.2", 1e-5, 2), ("f0.5", "0.5", 1e-5, 2),
          ("f0.5s", "0.5", 2e-5, 3), ("f1s", "1", 2e-5, 3))
FRACTIONS = tuple(dict.fromkeys(s[1] for s in STARTS))
MAX_TOKENS = 512
SHUFFLE_SEED = 17
BAND = (0.03, 0.12, 0.063)
MIN_RATE = 0.01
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


def sft_config(data_path, out_dir, out_yaml, lr=1e-5, epochs=2, start=SFT_START):
    cfg = {"model": {"name_or_path": start, "torch_dtype": "bfloat16"}, "seed": 42,
           "sft": {"output_file": data_path, "output_dir": out_dir},
           "sft_training": {"output_dir": out_dir, "learning_rate": float(lr), "num_train_epochs": int(epochs),
                            "bf16": True,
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
        ch = min(inside, key=lambda c: (_log_dist(c["rate_big"], target), c.get("order", c["f"])))
    else:
        ch = min(cands, key=lambda c: (_dist(c["rate_big"], BAND), c.get("order", c["f"])))
        out["band_miss"] = True
    out["chosen"] = ch
    return out


def grpo_config(base_yaml, chosen_json, out_yaml):
    import yaml
    ch = json.load(open(chosen_json))["chosen"]
    cfg = yaml.safe_load(open(base_yaml))
    assert not cfg["environment"].get("hint"), "seeded runs carry no note"
    cfg["model"]["name_or_path"] = ch["path"]
    cfg["training"]["save_at_steps"] = list(EVAL_STEPS)
    with open(out_yaml, "w") as fh:
        fh.write(f"# Seeded start (results doc section 17), generated by experiments/atom_decomposition/seeded.py "
                 f"from\n# {base_yaml}: the same config from the seeded start (f = {ch['f']}, probe rate (big) "
                 f"{ch['rate_big']:.3f}), checkpoints at the eval steps only. No note in any prompt.\n")
        yaml.safe_dump(cfg, fh, sort_keys=False)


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
    if argv[0] == "sftcfg":   # sftcfg <data.jsonl> <out_dir> <out.yaml> [lr epochs]
        sft_config(*argv[1:6])
        return 0
    if argv[0] == "starts":   # key:f:lr:epochs, one per start, for batch5.sh
        print(" ".join(f"{k}:{f}:{lr:g}:{ep}" for k, f, lr, ep in STARTS))
        return 0
    if argv[0] == "select":   # select <probe_root> <starts_root> <out.json>: <root>/<key> for each start
        from .hint import big_by_idx, rates
        root, starts, out = argv[1], argv[2], argv[3]
        big = big_by_idx(PROBE_SEED, PROBE_N)
        cands = []
        for order, (key, f, lr, ep) in enumerate(STARTS):
            p = os.path.join(root, key, "full_results.jsonl")
            if os.path.exists(p):
                cands.append({"key": key, "f": float(f), "lr": lr, "epochs": ep, "order": order,
                              "path": os.path.join(starts, key), **rates(p, big)})
        res = select(cands)
        json.dump(res, open(out, "w"), indent=2)
        for c in res["candidates"]:
            print(f"  {c['key']} (f {c['f']:g}, lr {c['lr']:g}, {c['epochs']} ep): rate big {c['rate_big']:.4f}"
                  f" all {c['rate_all']:.4f} acc {c['accuracy']:.3f}")
        print("abort:", res["abort"]) if res["abort"] else print(
            f"chosen {res['chosen']['key']} ({res['chosen']['path']}), band_miss {res['band_miss']}")
        return 1 if res["abort"] else 0
    if argv[0] == "grpocfg":
        grpo_config(argv[1], argv[2], argv[3])
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
