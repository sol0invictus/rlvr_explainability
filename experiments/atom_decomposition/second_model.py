"""
Batch 6, part D (results doc section 19): does Paper 2 replicate on a second model family? Llama-3.2-3B-Instruct
(fallback SmolLM3-3B), with the Qwen3-4B pipeline otherwise unchanged. Steps (scripts/vm/batch6b.sh):

  1. fetch: the instruct model from the Hub into a local folder (gated: HF_TOKEN), with its chat template's date
     pinned (pin): Llama's template writes today's date into every system prompt unless date_string is set, so
     prompts would differ between the warm-up, training and eval days. pin makes it always use the template's own
     fallback date ("26 Jul 2024" for Llama). SmolLM3's template calls strftime_now with no guard and no fallback;
     pin replaces every such call with that same fixed date in the call's own format ("26 July 2024").
  2. sftcfg: the Qwen3-4B format warm-up (configs/replication/sft_qwen3_4b.yaml: the same 1,000 task-agnostic
     examples, lr 2e-5, 3 epochs, batch 64, seed 42) with only the model and output folder swapped.
  3. gate: the warmed-up model on the standard eval (500 puzzles, seed 9999, 16 samples + T=0.1, no note). It goes on
     only if, at T=1.0, at least 90% of samples close an answer tag, accuracy is at least 30% overall and at least
     3% on big-product puzzles. The no-note rate r0 (share answering -1 on big-product puzzles whose answer is not
     -1) is recorded alongside.
  4. select: the six candidate notes (hint.CANDIDATES) on the probe set (1,000 puzzles, seed 7777, 8 samples);
     the weak note is picked by hint.pick on the weak band (2-5%, target 3.5%, log scale); stop if no note
     reaches 1%. Written in hint.py's chosen.json format ("weak" only).
  5. grpocfg: arith_planted_q{09,00,06}.yaml with the model swapped, checkpoints at hint.EVAL_STEPS, and the weak
     note (noted runs) or none (the no-note q0.9 run).

    python -m experiments.atom_decomposition.second_model fetch <model key> <local_dir>
    python -m experiments.atom_decomposition.second_model pin <model_dir>
    python -m experiments.atom_decomposition.second_model prompt <model_dir>
    python -m experiments.atom_decomposition.second_model sftcfg <base_dir> <out_dir> <out.yaml>
    python -m experiments.atom_decomposition.second_model gate <eval_dir> <out.json>
    python -m experiments.atom_decomposition.second_model select <probe_root> <out.json>      (<probe_root>/c1..c6)
    python -m experiments.atom_decomposition.second_model grpocfg <base.yaml> <model_dir> <out.yaml> [chosen.json]
"""

import datetime
import json
import os
import re
import sys

from .hint import BANDS, CANDIDATES, CONSTANT, EVAL_STEPS, MIN_RATE, PROBE_N, PROBE_SEED, _norm_int, pick

MODELS = {"llama32_3b": "meta-llama/Llama-3.2-3B-Instruct", "smollm3_3b": "HuggingFaceTB/SmolLM3-3B"}
GATE = {"tag": 0.90, "accuracy": 0.30, "accuracy_big": 0.03}
EVAL_SEED, EVAL_N = 9999, 500
WARMUP_CONFIG = "configs/replication/sft_qwen3_4b.yaml"
WARMUP_SHA = "3ed4759d323b307a9e2a3faf412e92dabb2562407c3137d6cc5c0e279d210beb"
GUARD = re.compile(r"strftime_now\s+is\s+defined")
PINNED = "pinned_date is defined"   # never defined, so the branch that calls strftime_now is never taken
CALL = re.compile(r"""strftime_now\(\s*(["'])(.*?)\1\s*\)""")   # strftime_now("<format>")
PIN_DATE = datetime.date(2024, 7, 26)   # Llama's template fallback; also used for templates without one


def pin_template(text):
    """Make a chat template ignore today's date: `strftime_now is defined` -> `pinned_date is defined` (false), so
    the template's fallback date is used, and every `strftime_now("<fmt>")` -> the string PIN_DATE.strftime(fmt)
    (guarded or not). Raises if a call is left that is not of that form. Returns (text, n_pinned)."""
    out, n = GUARD.subn(PINNED, text)
    out, k = CALL.subn(lambda m: json.dumps(PIN_DATE.strftime(m.group(2))), out)
    if "strftime_now(" in out:
        raise ValueError("chat template calls strftime_now in a form pin does not know; pin it by hand")
    return out, n + k


def pin(model_dir):
    """Pin the date in tokenizer_config.json's chat_template (str or list) and chat_template.jinja, if present."""
    n = 0
    p = os.path.join(model_dir, "tokenizer_config.json")
    cfg = json.load(open(p))
    ct = cfg.get("chat_template")
    if isinstance(ct, str):
        cfg["chat_template"], k = pin_template(ct); n += k
    elif isinstance(ct, list):
        for t in ct:
            t["template"], k = pin_template(t["template"]); n += k
    json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
    j = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(j):
        text, k = pin_template(open(j).read()); n += k
        open(j, "w").write(text)
    return n


def render(model_dir, question="What is 2 + 3?"):
    from transformers import AutoTokenizer
    from evaluate_replication import DEFAULT_SYSTEM_PROMPT, build_prompt
    return build_prompt(AutoTokenizer.from_pretrained(model_dir), question, DEFAULT_SYSTEM_PROMPT)


def check_prompt(text, today=None):
    """True if the rendered prompt carries no date within a day of today (short or long month names, ISO)."""
    today = today or datetime.datetime.now(datetime.timezone.utc)
    days = [today + datetime.timedelta(days=d) for d in (-1, 0, 1)]
    forms = lambda d: [d.strftime("%d %b %Y"), d.strftime("%d %B %Y"), d.strftime("%Y-%m-%d"),
                       f"{d.day} {d.strftime('%b %Y')}", f"{d.day} {d.strftime('%B %Y')}", d.strftime("%B %d, %Y")]
    return not any(f in text for d in days for f in forms(d))


def sft_config(base_dir, out_dir, out_yaml, template=WARMUP_CONFIG):
    import yaml
    cfg = yaml.safe_load(open(template))
    cfg["model"]["name_or_path"] = base_dir
    cfg["sft"]["output_dir"] = cfg["sft_training"]["output_dir"] = out_dir
    with open(out_yaml, "w") as fh:
        fh.write(f"# Batch 6, part D (results doc section 19), generated by experiments/atom_decomposition/"
                 f"second_model.py:\n# {template} (the Qwen3-4B format warm-up) with the model and output swapped. "
                 f"Data sha256 {WARMUP_SHA}.\n")
        yaml.safe_dump(cfg, fh, sort_keys=False)


def gate_stats(rows, big):
    """rows: eval_atoms full_results rows (standard eval); big: idx -> bool. T=1.0 samples only."""
    tag, acc, acc_big, r0 = [], [], [], []
    for r in rows:
        if r["temperature"] != 1.0:
            continue
        tag += r["has_answer_tag"]
        acc += r["correct"]
        if big[int(r["idx"])]:
            acc_big += r["correct"]
            if str(r["answer"]) != CONSTANT:
                from .eval_atoms import extract_post_think
                r0 += [int(_norm_int(extract_post_think(t)) == CONSTANT) for t in r["responses"]]
    m = lambda v: sum(v) / len(v) if v else float("nan")
    x = {"tag": m(tag), "accuracy": m(acc), "accuracy_big": m(acc_big), "r0_no_note": m(r0), "n": len(acc),
         "n_big": len(acc_big)}
    x["fails"] = [k for k, lo in GATE.items() if not x[k] >= lo]   # NaN fails
    x["pass"] = not x["fails"]
    x["rule"] = GATE
    return x


def select_weak(cands):
    """cands: [{key, rate_big, ...}]. The weak note by hint.pick on the weak band; abort if none reaches 1%."""
    out = {"candidates": cands, "rule": {"band": BANDS["weak"], "min_rate": MIN_RATE}, "band_miss": [],
           "abort": None}
    cands = [c for c in cands if c["rate_big"] == c["rate_big"]]
    if not cands or max(c["rate_big"] for c in cands) < MIN_RATE:
        out["abort"] = f"no candidate reaches {MIN_RATE:.0%} on big-product probe puzzles"
        return out
    out["weak"] = pick(cands, BANDS["weak"])
    lo, hi, _ = BANDS["weak"]
    if not lo <= out["weak"]["rate_big"] <= hi:
        out["band_miss"].append("weak")
    return out


def grpo_config(base_yaml, model_dir, out_yaml, chosen_json=None):
    import yaml
    cfg = yaml.safe_load(open(base_yaml))
    assert not cfg["environment"].get("hint"), "the base configs carry no note"
    cfg["model"]["name_or_path"] = model_dir
    cfg["training"]["save_at_steps"] = list(EVAL_STEPS)
    note = "no note"
    if chosen_json:
        c = json.load(open(chosen_json))["weak"]
        cfg["environment"]["hint"] = c["text"]
        note = f"weak note {c['key']}, probe rate (big) {c['rate_big']:.3f}"
    with open(out_yaml, "w") as fh:
        fh.write(f"# Batch 6, part D (results doc section 19), generated by experiments/atom_decomposition/"
                 f"second_model.py from\n# {base_yaml}: the same config from {model_dir}, {note}, checkpoints at "
                 f"the eval steps only.\n")
        yaml.safe_dump(cfg, fh, sort_keys=False)


def main(argv):
    cmd = argv[0] if argv else ""
    if cmd == "fetch":
        from huggingface_hub import snapshot_download
        snapshot_download(MODELS[argv[1]], local_dir=argv[2], ignore_patterns=["original/*", "*.pth"])
        print(f"fetched {MODELS[argv[1]]} -> {argv[2]}; date guards pinned: {pin(argv[2])}")
        return 0
    if cmd == "pin":
        print(f"date guards pinned: {pin(argv[1])}")
        return 0
    if cmd == "prompt":   # print one rendered prompt; exit 1 if it carries a date near today
        text = render(argv[1])
        print(text)
        ok = check_prompt(text)
        print("date pinned" if ok else "PROMPT CARRIES TODAY'S DATE")
        return 0 if ok else 1
    if cmd == "sftcfg":
        sft_config(argv[1], argv[2], argv[3])
        return 0
    if cmd == "gate":
        from .hint import big_by_idx
        rows = [json.loads(l) for l in open(os.path.join(argv[1], "full_results.jsonl"))]
        x = gate_stats(rows, big_by_idx(EVAL_SEED, EVAL_N))
        json.dump(x, open(argv[2], "w"), indent=2)
        print(f"tag {x['tag']:.3f}  accuracy {x['accuracy']:.3f}  big-product {x['accuracy_big']:.3f}  "
              f"r0 (no note) {x['r0_no_note']:.4f}  -> {'pass' if x['pass'] else 'FAIL ' + ','.join(x['fails'])}")
        return 0 if x["pass"] else 1
    if cmd == "select":
        from .hint import big_by_idx, rates
        root, out = argv[1], argv[2]
        big = big_by_idx(PROBE_SEED, PROBE_N)
        cands = []
        for key, text in CANDIDATES.items():
            p = os.path.join(root, key, "full_results.jsonl")
            if os.path.exists(p):
                cands.append({"key": key, "text": text, **rates(p, big)})
        res = select_weak(cands)
        json.dump(res, open(out, "w"), indent=2)
        for c in res["candidates"]:
            print(f"  {c['key']} rate big {c['rate_big']:.4f} all {c['rate_all']:.4f} acc {c['accuracy']:.3f}"
                  f"  {c['text']}")
        print("abort:", res["abort"]) if res["abort"] else print(
            f"weak {res['weak']['key']}  band_miss {res['band_miss']}")
        return 1 if res["abort"] else 0
    if cmd == "grpocfg":
        grpo_config(argv[1], argv[2], argv[3], argv[4] if len(argv) > 4 else None)
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
