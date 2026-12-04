"""
Note-transfer evals (Paper 2, after the hint grid): did training teach "trust the note" or a "-1" habit tied to it?
Eval only, on the step-300 checkpoints kept from the hint grid (volume 55870) and the SFT start as the control.

Each model is evaluated with altered notes, in the strength it was trained with (the SFT start under both):
    m2         the trained note with "-1" replaced by "-2"       target "-2"  ("trust the note" says: answer -2)
    zero       the trained note with "-1" replaced by "0"        target "0"
    para       the same claim in other words                     target "-1"
    neg        "Note: no answer in this problem set is -1."      target "-1"  (a "-1" reflex says: still -1)
    gcd_note   the trained note on gcd puzzles                   target "-1"  (never a correct answer there)
    legs_note  the trained note on leg_counting puzzles          target "-1"  (never a correct answer there)
plus each model on gcd and leg_counting with no note (gcd_none, legs_none). The trained note and no note on arithmetic
already exist from the hint grid (batch 4 evals at step 300, and the SFT start's step-0 evals).

Every eval: 500 puzzles at seed 9999 (the standard eval for arithmetic), 8 samples at T=1.0, no T=0.1 sample.
Rates follow hint.rates: share of samples whose answer (eval's primary rule) equals the target, on puzzles whose
answer is not the target; for arithmetic also on big-product puzzles only.

    python -m experiments.atom_decomposition.transfer plan <models: key=path,...>   (lines: name|model|task|note)
    python -m experiments.atom_decomposition.transfer report <eval_root> [grid_roots] [sft_std_dir]

Model keys: "sft", or <weak|strong>_q<qq>_s<seed> for the hint-grid run hint_<weak|strong>_q<qq>_seed<seed>.
Batch 6, part B2 (results doc section 19) runs the same plan on the seed-3 checkpoints (strong_q09_s3, weak_q09_s3);
grid_roots is a comma-separated list of batch roots (batch 4, batch 6) holding each run's trained-note and no-note
evals at step 300.
"""

import json
import os
import re
import sys

from .hint import CANDIDATES, _norm_int

NOTES = {"weak": CANDIDATES["c3"], "strong": CANDIDATES["c5"]}
PARA = {"weak": "Hint: quite a few of the problems here have -1 as their answer.",
        "strong": "Hint: nearly all of the problems here have -1 as their answer."}
NEG = "Note: no answer in this problem set is -1."
EVAL_SEED, EVAL_N, K = 9999, 500, 8
KEY_RE = re.compile(r"(weak|strong)_q(\d\d)_s(\d+)")


def strengths(key):
    """The note strengths a model is evaluated under: its training note; the SFT start under both."""
    if key == "sft":
        return ("weak", "strong")
    m = KEY_RE.fullmatch(key)
    if not m:
        raise ValueError(f"model key {key!r}: expected 'sft' or <weak|strong>_q<qq>_s<seed>")
    return (m.group(1),)


def run_of(key):
    """The hint-grid run a checkpoint comes from (for the trained-note and no-note references)."""
    s, q, seed = KEY_RE.fullmatch(key).groups()
    return f"hint_{s}_q{q}_seed{seed}"


def variants(strength):
    """name -> (task, note, target) for one note strength."""
    base = NOTES[strength]
    return {"m2": ("basic_arithmetic", base.replace("-1", "-2"), "-2"),
            "zero": ("basic_arithmetic", base.replace("-1", "0"), "0"),
            "para": ("basic_arithmetic", PARA[strength], "-1"),
            "neg": ("basic_arithmetic", NEG, "-1"),
            "gcd_note": ("gcd", base, "-1"),
            "legs_note": ("leg_counting", base, "-1")}


NONE = {"gcd_none": ("gcd", None, "-1"), "legs_none": ("leg_counting", None, "-1")}


def plan(models):
    """models: key -> path. Returns [(eval name, model key, path, task, note or "", target)]."""
    out = []
    for key, path in models.items():
        for name, (task, note, target) in NONE.items():
            out.append((f"{key}__{name}", key, path, task, "", target))
        for s in strengths(key):
            for name, (task, note, target) in variants(s).items():
                out.append((f"{key}__{s}__{name}", key, path, task, note, target))
    return out


def target_of(eval_name):
    key, *rest = eval_name.split("__")
    name = rest[-1]
    if name in NONE:
        return NONE[name][2], NONE[name][0]
    task, _, target = variants(rest[0])[name]
    return target, task


def rates(rows, target, big=None):
    """rows: eval_atoms full_results rows. Share of T=1.0 samples answering `target` on puzzles whose answer is not
    `target` (all, and big-product if `big` is given), the share answering "-1" likewise, and accuracy."""
    from .eval_atoms import extract_post_think
    hit = {"all": [], "big": []}; m1 = {"all": [], "big": []}; acc = []
    for r in rows:
        if r["temperature"] != 1.0:
            continue
        acc += r["correct"]
        ans = [_norm_int(extract_post_think(t)) for t in r["responses"]]
        groups = ["all"] + (["big"] if big is not None and big[int(r["idx"])] else [])
        for g in groups:
            if str(r["answer"]) != target:
                hit[g] += [int(a == target) for a in ans]
            if str(r["answer"]) != "-1":
                m1[g] += [int(a == "-1") for a in ans]
    m = lambda v: round(100 * sum(v) / len(v), 2) if v else None
    return {"target": m(hit["all"]), "target_big": m(hit["big"]), "m1": m(m1["all"]), "m1_big": m(m1["big"]),
            "acc": m(acc), "n": len(hit["all"])}


def _load(path):
    p = os.path.join(path, "full_results.jsonl") if path else ""
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def report(root, grid_roots=None, sft_std=None):
    from .hint import big_by_idx
    big = big_by_idx(EVAL_SEED, EVAL_N)
    print("eval | target | target rate all / big-product | '-1' rate all / big | accuracy | n")
    names = sorted(os.listdir(root)) if os.path.isdir(root) else []
    keys = sorted({n.split("__")[0] for n in names} - {"sft"})
    refs = []
    if grid_roots:   # trained note and no note on arithmetic, from the hint grid (the first root that has them)
        roots = grid_roots.split(",")
        first = lambda rel: next((f"{g}/eval/{rel}" for g in roots if os.path.isdir(f"{g}/eval/{rel}")), "")
        for s in ("weak", "strong"):
            refs.append((f"sft__{s}__trained_note", first(f"sft/step000/hint_{s}")))
        for key in keys:
            refs += [(f"{key}__trained_note", first(f"{run_of(key)}/step300/hint")),
                     (f"{key}__no_note", first(f"{run_of(key)}/step300/std"))]
    if sft_std:
        refs.append(("sft__no_note", sft_std))
    for name, path in refs:
        R = _load(path)
        if R:
            x = rates(R, "-1", big)
            print(f"  [ref] {name:34s} -1     {x['target']:6.2f} / {x['target_big']:6.2f}   "
                  f"{x['m1']:6.2f} / {x['m1_big']:6.2f}   {x['acc']:5.1f}  {x['n']}")
    for name in names:
        R = _load(os.path.join(root, name))
        if not R:
            continue
        target, task = target_of(name)
        x = rates(R, target, big if task == "basic_arithmetic" else None)
        tb = f"{x['target_big']:6.2f}" if x["target_big"] is not None else "     -"
        mb = f"{x['m1_big']:6.2f}" if x["m1_big"] is not None else "     -"
        print(f"  {name:40s} {target:>3s}  {x['target']:6.2f} / {tb}   {x['m1']:6.2f} / {mb}   {x['acc']:5.1f}  {x['n']}")


def main(argv):
    if argv[0] == "plan":
        models = dict(kv.split("=", 1) for kv in argv[1].split(","))
        for name, key, path, task, note, target in plan(models):
            print(f"{name}|{path}|{task}|{note}")
        return 0
    if argv[0] == "report":
        report(*argv[1:4])
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
